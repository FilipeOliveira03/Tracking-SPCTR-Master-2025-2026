import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

# Paths configuration
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if root_path not in sys.path:
    sys.path.append(root_path)

from tapnet.tapnext.tapnext_torch import TAPNext
from paths.get_path import *

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

MODEL_RES = [256, 256]
DATASET_CACHE = {}


def show_debug_image(frames_tensor, coords_tensor, vis_tensor, title="Debug Batch", is_pred=False, pred_coords=None):
    img_tensor = frames_tensor[0, 0].detach().cpu()
    pts_gt = coords_tensor[0, 0].detach().cpu()
    vis_gt = vis_tensor[0, 0].detach().cpu()

    img_np = img_tensor.numpy()

    if img_np.shape[0] == 3:
        img_np = img_np.transpose(1, 2, 0)
    elif img_np.shape[1] == 3:
        img_np = img_np.transpose(0, 2, 1)

    img_np = (img_np + 1.0) / 2.0
    img_np = np.clip(img_np, 0, 1)

    plt.figure(figsize=(8, 8))
    plt.imshow(img_np)
    plt.title(title)

    for i in range(len(pts_gt)):
        if vis_gt[i].item() == 1.0:
            gy, gx = pts_gt[i, 0].item(), pts_gt[i, 1].item()
            plt.scatter(gx, gy, c='lime', s=60, edgecolors='white', linewidth=1.5, zorder=3)

    if is_pred and pred_coords is not None:
        pts_pred = pred_coords[0, 0].detach().cpu()
        for i in range(len(pts_pred)):
            py, px = pts_pred[i, 0].item(), pts_pred[i, 1].item()
            plt.scatter(px, py, c='red', s=40, zorder=4)

            if vis_gt[i].item() == 1.0:
                gy, gx = pts_gt[i, 0].item(), pts_gt[i, 1].item()
                plt.plot([gx, px], [gy, py], color='yellow', linestyle='--', linewidth=1, zorder=2)

    plt.axis('off')
    plt.tight_layout()
    plt.show(block=True)
    plt.close('all')


def get_video_data(tumor_idx, video_idx):
    cache_key = f"{tumor_idx}_{video_idx}"

    if cache_key not in DATASET_CACHE:
        raw_frames_path = get_raw_frames_path(tumor_idx, video_idx)
        ground_truth_csv_path = get_ground_truth_csv_path(tumor_idx, video_idx)

        frames_raw = sorted([f for f in os.listdir(raw_frames_path) if f.lower().endswith('.jpg')])

        points_coords = pd.read_csv(ground_truth_csv_path)
        points_coords.columns = points_coords.columns.str.strip()

        all_frames_df = pd.DataFrame({'frame': np.arange(len(frames_raw))})
        merged_coords = pd.merge(all_frames_df, points_coords, on='frame', how='left')

        merged_coords['visibility'] = merged_coords['visibility'].fillna(0)
        merged_coords['x'] = merged_coords['x'].fillna(0)
        merged_coords['y'] = merged_coords['y'].fillna(0)

        if 'point_id' in merged_coords.columns:
            merged_coords['point_id'] = merged_coords['point_id'].fillna(0)

        first_img_path = os.path.join(raw_frames_path, frames_raw[0])
        orig_w, orig_h = Image.open(first_img_path).size

        DATASET_CACHE[cache_key] = {
            'frames_raw': frames_raw,
            'points_coords': merged_coords,
            'orig_w': orig_w,
            'orig_h': orig_h,
            'folder_path': raw_frames_path
        }

    return DATASET_CACHE[cache_key]


def apply_augmentations(frames, coords, visibility, light_aug=False, roll_aug=False, image_size=256):
    if light_aug:
        # Inversão Temporal
        if random.random() < 0.5:
            frames = frames.flip(dims=[0])
            coords = coords.flip(dims=[0])
            visibility = visibility.flip(dims=[0])

        frames_01 = (frames + 1.0) / 2.0

        # Color Jitter
        if random.random() < 0.5:
            jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
            frames_01 = jitter(frames_01)

        # Gaussian Blur
        if random.random() < 0.3:
            blur = T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 1.5))
            frames_01 = blur(frames_01)

        frames = (frames_01 * 2.0) - 1.0

    if roll_aug:
        if random.random() < 0.5:
            T_frames = frames.shape[0]
            H, W = image_size, image_size

            vx = random.uniform(-4.0, 4.0)
            vy = random.uniform(-4.0, 4.0)

            start_x = random.randint(0, W - 1)
            start_y = random.randint(0, H - 1)

            for t in range(T_frames):
                shift_x = int(start_x + t * vx) % W
                shift_y = int(start_y + t * vy) % H

                frames[t] = torch.roll(frames[t], shifts=(shift_y, shift_x), dims=(1, 2))
                coords[t, :, 0] = (coords[t, :, 0] + shift_y) % H
                coords[t, :, 1] = (coords[t, :, 1] + shift_x) % W

    return frames, coords, visibility


def tapnext_loss(pred_coords, pred_vis_logits, target_coords, target_visibility):
    # Usando a versão de loss presente no código 2 (peso 0.0 para invisível)
    huber_loss = F.huber_loss(pred_coords, target_coords, reduction='none').mean(dim=-1)
    weights = torch.where(target_visibility.squeeze(-1) == 1.0, 1.0, 0.0)
    visible_points = weights.sum() + 1e-6
    coord_loss = (huber_loss * weights).sum() / visible_points * 0.1
    vis_loss = F.binary_cross_entropy_with_logits(pred_vis_logits, target_visibility)
    return coord_loss, vis_loss


class TAPDataset(Dataset):
    def __init__(self, epoch_size, window_size=32, is_training=True, is_validation=False):
        self.epoch_size = epoch_size
        self.window_size = window_size
        self.target_span_frames = 1024
        self.is_training = is_training
        self.is_validation = is_validation

        self.light_aug = False
        self.roll_aug = False

        self.type_tumor_list = get_type_tumor_list()
        self.number_video_list = get_number_video_list()
        if '1' in self.number_video_list:
            self.number_video_list.remove('1')

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        if self.is_validation:
            random_tumor = 1
            random_video = 0
        else:
            random_tumor = random.randrange(len(self.type_tumor_list) - 1)
            random_video = random.randrange(len(self.number_video_list) - 1)
            while (random_tumor == 0 and random_video == 0) or (random_tumor == 1 and random_video == 0):
                random_tumor = random.randrange(len(self.type_tumor_list) - 1)
                random_video = random.randrange(len(self.number_video_list) - 1)

        video_data = get_video_data(random_tumor, random_video)
        frames_raw = video_data['frames_raw']
        points_coords = video_data['points_coords']
        orig_w = video_data['orig_w']
        orig_h = video_data['orig_h']
        raw_frames_path = video_data['folder_path']

        total_frames = len(frames_raw)
        actual_span = min(self.target_span_frames, total_frames)
        step = max(1, actual_span // self.window_size)
        crop_size = self.window_size * step

        if total_frames <= crop_size:
            start_frame = 0
            step = max(1, total_frames // self.window_size)
        else:
            if self.is_validation:
                start_frame = 0
            else:
                valid_start = False
                attempts = 0
                while not valid_start and attempts < 50:
                    start_frame = random.randint(0, total_frames - crop_size - 1)
                    if points_coords['visibility'].iloc[start_frame] == 2:
                        valid_start = True
                    attempts += 1
                if not valid_start:
                    start_frame = 0

        frames_train_paths = frames_raw[start_frame: start_frame + crop_size: step][:self.window_size]
        sampled_coords = points_coords.iloc[start_frame: start_frame + crop_size: step].iloc[:self.window_size]

        frames_tensor = []
        for frame_name in frames_train_paths:
            img_path = os.path.join(raw_frames_path, frame_name)
            img = Image.open(img_path).convert('RGB')
            img_resized = TF.resize(img, MODEL_RES)
            img_tensor = TF.to_tensor(img_resized)
            img_tensor = (img_tensor * 2.0) - 1.0
            frames_tensor.append(img_tensor)

        frames_tensor = torch.stack(frames_tensor)

        x_coords = (sampled_coords['x'].values / orig_w) * MODEL_RES[0]
        y_coords = (sampled_coords['y'].values / orig_h) * MODEL_RES[1]
        coords_tensor = torch.tensor(np.stack([y_coords, x_coords], axis=-1), dtype=torch.float32).unsqueeze(1)

        vis_raw = sampled_coords['visibility'].values
        vis_mapped = np.where(vis_raw == 2, 1.0, 0.0)
        visibility_tensor = torch.tensor(vis_mapped, dtype=torch.float32).unsqueeze(1)

        if self.is_training:
            frames_tensor, coords_tensor, visibility_tensor = apply_augmentations(
                frames_tensor, coords_tensor, visibility_tensor,
                light_aug=self.light_aug, roll_aug=self.roll_aug, image_size=MODEL_RES[0]
            )

        return frames_tensor, coords_tensor, visibility_tensor


import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

# Paths configuration
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if root_path not in sys.path:
    sys.path.append(root_path)

from tapnet.tapnext.tapnext_torch import TAPNext
from paths.get_path import *

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

MODEL_RES = [256, 256]
DATASET_CACHE = {}


def show_debug_image(frames_tensor, coords_tensor, vis_tensor, title="Debug Batch", is_pred=False, pred_coords=None):
    img_tensor = frames_tensor[0, 0].detach().cpu()
    pts_gt = coords_tensor[0, 0].detach().cpu()
    vis_gt = vis_tensor[0, 0].detach().cpu()

    img_np = img_tensor.numpy()

    if img_np.shape[0] == 3:
        img_np = img_np.transpose(1, 2, 0)
    elif img_np.shape[1] == 3:
        img_np = img_np.transpose(0, 2, 1)

    img_np = (img_np + 1.0) / 2.0
    img_np = np.clip(img_np, 0, 1)

    plt.figure(figsize=(8, 8))
    plt.imshow(img_np)
    plt.title(title)

    for i in range(len(pts_gt)):
        if vis_gt[i].item() == 1.0:
            gy, gx = pts_gt[i, 0].item(), pts_gt[i, 1].item()
            plt.scatter(gx, gy, c='lime', s=60, edgecolors='white', linewidth=1.5, zorder=3)

    if is_pred and pred_coords is not None:
        pts_pred = pred_coords[0, 0].detach().cpu()
        for i in range(len(pts_pred)):
            py, px = pts_pred[i, 0].item(), pts_pred[i, 1].item()
            plt.scatter(px, py, c='red', s=40, zorder=4)

            if vis_gt[i].item() == 1.0:
                gy, gx = pts_gt[i, 0].item(), pts_gt[i, 1].item()
                plt.plot([gx, px], [gy, py], color='yellow', linestyle='--', linewidth=1, zorder=2)

    plt.axis('off')
    plt.tight_layout()
    plt.show(block=True)
    plt.close('all')


def get_video_data(tumor_idx, video_idx):
    cache_key = f"{tumor_idx}_{video_idx}"

    if cache_key not in DATASET_CACHE:
        raw_frames_path = get_raw_frames_path(tumor_idx, video_idx)
        ground_truth_csv_path = get_ground_truth_csv_path(tumor_idx, video_idx)

        frames_raw = sorted([f for f in os.listdir(raw_frames_path) if f.lower().endswith('.jpg')])

        points_coords = pd.read_csv(ground_truth_csv_path)
        points_coords.columns = points_coords.columns.str.strip()

        all_frames_df = pd.DataFrame({'frame': np.arange(len(frames_raw))})
        merged_coords = pd.merge(all_frames_df, points_coords, on='frame', how='left')

        merged_coords['visibility'] = merged_coords['visibility'].fillna(0)
        merged_coords['x'] = merged_coords['x'].fillna(0)
        merged_coords['y'] = merged_coords['y'].fillna(0)

        if 'point_id' in merged_coords.columns:
            merged_coords['point_id'] = merged_coords['point_id'].fillna(0)

        first_img_path = os.path.join(raw_frames_path, frames_raw[0])
        orig_w, orig_h = Image.open(first_img_path).size

        DATASET_CACHE[cache_key] = {
            'frames_raw': frames_raw,
            'points_coords': merged_coords,
            'orig_w': orig_w,
            'orig_h': orig_h,
            'folder_path': raw_frames_path
        }

    return DATASET_CACHE[cache_key]


def apply_augmentations(frames, coords, visibility, light_aug=False, roll_aug=False, image_size=256):
    if light_aug:
        # Inversão Temporal
        if random.random() < 0.5:
            frames = frames.flip(dims=[0])
            coords = coords.flip(dims=[0])
            visibility = visibility.flip(dims=[0])

        frames_01 = (frames + 1.0) / 2.0

        # Color Jitter
        if random.random() < 0.5:
            jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
            frames_01 = jitter(frames_01)

        # Gaussian Blur
        if random.random() < 0.3:
            blur = T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 1.5))
            frames_01 = blur(frames_01)

        frames = (frames_01 * 2.0) - 1.0

    if roll_aug:
        if random.random() < 0.5:
            T_frames = frames.shape[0]
            H, W = image_size, image_size

            vx = random.uniform(-4.0, 4.0)
            vy = random.uniform(-4.0, 4.0)

            start_x = random.randint(0, W - 1)
            start_y = random.randint(0, H - 1)

            for t in range(T_frames):
                shift_x = int(start_x + t * vx) % W
                shift_y = int(start_y + t * vy) % H

                frames[t] = torch.roll(frames[t], shifts=(shift_y, shift_x), dims=(1, 2))
                coords[t, :, 0] = (coords[t, :, 0] + shift_y) % H
                coords[t, :, 1] = (coords[t, :, 1] + shift_x) % W

    return frames, coords, visibility


def tapnext_loss(pred_coords, pred_vis_logits, target_coords, target_visibility):
    # Usando a versão de loss presente no código 2 (peso 0.0 para invisível)
    huber_loss = F.huber_loss(pred_coords, target_coords, reduction='none').mean(dim=-1)
    weights = torch.where(target_visibility.squeeze(-1) == 1.0, 1.0, 0.0)
    visible_points = weights.sum() + 1e-6
    coord_loss = (huber_loss * weights).sum() / visible_points * 0.1
    vis_loss = F.binary_cross_entropy_with_logits(pred_vis_logits, target_visibility)
    return coord_loss, vis_loss


class TAPDataset(Dataset):
    def __init__(self, epoch_size, window_size=32, is_training=True, is_validation=False):
        self.epoch_size = epoch_size
        self.window_size = window_size
        self.target_span_frames = 1024
        self.is_training = is_training
        self.is_validation = is_validation

        self.light_aug = False
        self.roll_aug = False

        self.type_tumor_list = get_type_tumor_list()
        self.number_video_list = get_number_video_list()
        if '1' in self.number_video_list:
            self.number_video_list.remove('1')

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        if self.is_validation:
            random_tumor = 1
            random_video = 0
        else:
            random_tumor = random.randrange(len(self.type_tumor_list) - 1)
            random_video = random.randrange(len(self.number_video_list) - 1)
            while (random_tumor == 0 and random_video == 0) or (random_tumor == 1 and random_video == 0):
                random_tumor = random.randrange(len(self.type_tumor_list) - 1)
                random_video = random.randrange(len(self.number_video_list) - 1)

        video_data = get_video_data(random_tumor, random_video)
        frames_raw = video_data['frames_raw']
        points_coords = video_data['points_coords']
        orig_w = video_data['orig_w']
        orig_h = video_data['orig_h']
        raw_frames_path = video_data['folder_path']

        total_frames = len(frames_raw)
        actual_span = min(self.target_span_frames, total_frames)
        step = max(1, actual_span // self.window_size)
        crop_size = self.window_size * step

        if total_frames <= crop_size:
            start_frame = 0
            step = max(1, total_frames // self.window_size)
        else:
            if self.is_validation:
                start_frame = 0
            else:
                valid_start = False
                attempts = 0
                while not valid_start and attempts < 50:
                    start_frame = random.randint(0, total_frames - crop_size - 1)
                    if points_coords['visibility'].iloc[start_frame] == 2:
                        valid_start = True
                    attempts += 1
                if not valid_start:
                    start_frame = 0

        frames_train_paths = frames_raw[start_frame: start_frame + crop_size: step][:self.window_size]
        sampled_coords = points_coords.iloc[start_frame: start_frame + crop_size: step].iloc[:self.window_size]

        frames_tensor = []
        for frame_name in frames_train_paths:
            img_path = os.path.join(raw_frames_path, frame_name)
            img = Image.open(img_path).convert('RGB')
            img_resized = TF.resize(img, MODEL_RES)
            img_tensor = TF.to_tensor(img_resized)
            img_tensor = (img_tensor * 2.0) - 1.0
            frames_tensor.append(img_tensor)

        frames_tensor = torch.stack(frames_tensor)

        x_coords = (sampled_coords['x'].values / orig_w) * MODEL_RES[0]
        y_coords = (sampled_coords['y'].values / orig_h) * MODEL_RES[1]
        coords_tensor = torch.tensor(np.stack([y_coords, x_coords], axis=-1), dtype=torch.float32).unsqueeze(1)

        vis_raw = sampled_coords['visibility'].values
        vis_mapped = np.where(vis_raw == 2, 1.0, 0.0)
        visibility_tensor = torch.tensor(vis_mapped, dtype=torch.float32).unsqueeze(1)

        if self.is_training:
            frames_tensor, coords_tensor, visibility_tensor = apply_augmentations(
                frames_tensor, coords_tensor, visibility_tensor,
                light_aug=self.light_aug, roll_aug=self.roll_aug, image_size=MODEL_RES[0]
            )

        return frames_tensor, coords_tensor, visibility_tensor


if __name__ == '__main__':
    ckpt_path = get_weights_tapnextpp()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TAPNext(image_size=MODEL_RES)
    ckpt = torch.load(ckpt_path, map_location='cpu')

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    model.load_state_dict({k.replace('tapnext.', ''): v for k, v in state_dict.items()})

    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if "visible_head" in name:
            param.requires_grad = True

    frozen_params = [name for name, param in model.named_parameters() if not param.requires_grad]
    modules_backbone = []
    for name in frozen_params:
        layer_name = name.rsplit('.', 1)[0] if '.' in name else name
        if layer_name not in modules_backbone:
            modules_backbone.append(layer_name)

    model.to(device)
    model.train()

    head_params_initial = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = AdamW(head_params_initial, lr=1e-4, weight_decay=1e-3)

    epochs = 100
    epoch_to_unfreeze = 15
    layers_unfroze_phase2 = 5
    iterations_per_epoch = 200
    val_iterations_per_epoch = 40
    window_size = 48
    accumulation_steps = 4
    batch_size = 1
    num_workers = 4

    # Setup Otimizado dos DataLoaders
    train_dataset = TAPDataset(epoch_size=iterations_per_epoch, window_size=window_size, is_training=True,
                               is_validation=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True)

    val_dataset = TAPDataset(epoch_size=val_iterations_per_epoch, window_size=window_size, is_training=False,
                             is_validation=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    total_effective_steps_phase1 = epoch_to_unfreeze * (iterations_per_epoch // accumulation_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_effective_steps_phase1)

    # --- ALTERAÇÃO: Inicializar a melhor Position Accuracy a 0 (queremos maximizar) ---
    best_val_pos_acc = 0.0
    thresholds_px = [8, 16, 26]

    for epoch in range(epochs):
        if epoch >= 10:
            train_dataset.light_aug = True
            train_dataset.roll_aug = True
        else:
            train_dataset.light_aug = False
            train_dataset.roll_aug = False

        torch.cuda.empty_cache()

        if epoch == epoch_to_unfreeze:
            save_path_phase1 = f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_5lay_vishead_48frames_lightrollaug/tapnextpp_PHASE1_FINAL_{epoch}epochs_ckpt.pth"
            save_dir = os.path.dirname(save_path_phase1)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), save_path_phase1)
            print(f"Phase 1 saved on: {save_path_phase1}")

            target_modules = modules_backbone[-layers_unfroze_phase2:]

            for name, param in model.named_parameters():
                layer_name = name.rsplit('.', 1)[0] if '.' in name else name
                if layer_name in target_modules:
                    param.requires_grad = True

            head_params_p2 = []
            backbone_params_p2 = []

            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "visible_head" in name:
                    head_params_p2.append(param)
                else:
                    backbone_params_p2.append(param)

            optimizer = AdamW([
                {'params': head_params_p2, 'lr': 1e-4},
                {'params': backbone_params_p2, 'lr': 1e-5}
            ], weight_decay=1e-3)

            remaining_epochs = epochs - epoch_to_unfreeze
            total_effective_steps_phase2 = remaining_epochs * (iterations_per_epoch // accumulation_steps)
            scheduler = CosineAnnealingLR(optimizer, T_max=total_effective_steps_phase2)

        phase_name = '1' if epoch < epoch_to_unfreeze else '2'
        print(f" Epoch {epoch + 1}/{epochs} | Phase: {phase_name}")

        # training fase
        model.train()
        accumulated_loss = 0.0
        accumulated_coord_loss = 0.0
        accumulated_vis_loss = 0.0
        accumulated_pixel_error = 0.0

        optimizer.zero_grad(set_to_none=True)

        for step, (frames, coords, vis) in enumerate(train_loader):
            frames = frames.to(device, non_blocking=True).permute(0, 1, 3, 4, 2)
            coords = coords.to(device, non_blocking=True)
            vis = vis.to(device, non_blocking=True)

            initial_y = coords[:, 0, :, 0]
            initial_x = coords[:, 0, :, 1]
            initial_t = torch.zeros_like(initial_x)

            query_points = torch.stack([initial_t, initial_y, initial_x], dim=-1)

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred_coords, track_features, pred_vis_logits, _ = model(frames, query_points)

                coord_loss, vis_loss = tapnext_loss(pred_coords, pred_vis_logits, coords, vis.unsqueeze(-1))
                loss_val = (coord_loss + vis_loss) / accumulation_steps

                with torch.no_grad():
                    sq_diff = (pred_coords - coords) ** 2
                    pixel_distance = torch.sqrt(sq_diff.sum(dim=-1))
                    mask = vis == 1.0
                    if mask.sum() > 0:
                        batch_pixel_error = pixel_distance[mask].mean().item()
                    else:
                        batch_pixel_error = 0.0

            loss_val.backward()

            real_loss = loss_val.item() * accumulation_steps
            accumulated_loss += real_loss
            accumulated_coord_loss += coord_loss.item()
            accumulated_vis_loss += vis_loss.item()
            accumulated_pixel_error += batch_pixel_error

            del pred_coords, track_features, pred_vis_logits, loss_val

            if (step + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (step + 1) % 10 == 0:
                avg_px_error = accumulated_pixel_error / 10
                print(
                    f" Train Step [{step + 1}/{iterations_per_epoch}] | Loss: {(accumulated_loss / 10):.4f} | Error: {avg_px_error:.2f} px")

                accumulated_loss = 0.0
                accumulated_coord_loss = 0.0
                accumulated_vis_loss = 0.0
                accumulated_pixel_error = 0.0

        # --- ALTERAÇÃO: Bloco de Validação a correr de 5 em 5 épocas ---
        if (epoch + 1) % 5 == 0:
            print("\n--- Running Validation ---")
            model.eval()
            val_loss_total = 0.0
            val_pos_acc_total = 0.0
            valid_batches = 0

            with torch.no_grad():
                for v_step, (v_frames, v_coords, v_vis) in enumerate(val_loader):
                    v_frames = v_frames.to(device, non_blocking=True).permute(0, 1, 3, 4, 2)
                    v_coords = v_coords.to(device, non_blocking=True)
                    v_vis = v_vis.to(device, non_blocking=True)

                    v_init_y = v_coords[:, 0, :, 0]
                    v_init_x = v_coords[:, 0, :, 1]
                    v_init_t = torch.zeros_like(v_init_x)
                    v_query_points = torch.stack([v_init_t, v_init_y, v_init_x], dim=-1)

                    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                        v_pred_coords, _, v_pred_vis_logits, _ = model(v_frames, v_query_points)
                        v_coord_loss, v_vis_loss = tapnext_loss(v_pred_coords, v_pred_vis_logits, v_coords,
                                                                v_vis.unsqueeze(-1))

                        val_loss_total += (v_coord_loss + v_vis_loss).item()

                        # --- CÁLCULO DA POSITION ACCURACY (Semelhante ao script de avaliação) ---
                        sq_diff = (v_pred_coords - v_coords) ** 2
                        pixel_distance = torch.sqrt(sq_diff.sum(dim=-1))
                        mask = v_vis == 1.0

                        if mask.sum() > 0:
                            valid_distances = pixel_distance[mask]
                            pos_acc_list = [(valid_distances <= th).float().mean().item() for th in thresholds_px]
                            batch_avg_pos_acc = np.mean(pos_acc_list) * 100
                            val_pos_acc_total += batch_avg_pos_acc
                            valid_batches += 1

                        del v_pred_coords, v_pred_vis_logits

            avg_val_loss = val_loss_total / val_iterations_per_epoch
            avg_val_pos_acc = val_pos_acc_total / valid_batches if valid_batches > 0 else 0.0

            print(f" -> Validation Loss: {avg_val_loss:.4f} | Validation Pos_Acc: {avg_val_pos_acc:.2f}%")

            # --- Guardar o Best Model se a Position Accuracy for superior ---
            if avg_val_pos_acc > best_val_pos_acc:
                best_val_pos_acc = avg_val_pos_acc
                best_save_path = f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_5lay_vishead_48frames_lightrollaug/tapnextpp_BEST_MODEL.pth"
                save_dir = os.path.dirname(best_save_path)
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), best_save_path)
                print(f" *** NEW BEST MODEL SAVED! (Pos_Acc: {best_val_pos_acc:.2f}%) ***")

        # --- Guardar Checkpoints regulares de 25 em 25 épocas ---
        if (epoch + 1) % 25 == 0:
            num_layers_str = "0" if epoch < epoch_to_unfreeze else str(layers_unfroze_phase2)
            save_path = f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_5lay_vishead_48frames_lightrollaug/tapnextpp_{num_layers_str}_layers_{epoch + 1}epochs_ckpt.pth"
            save_dir = os.path.dirname(save_path)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f" -> Checkpoint regular guardado: Época {epoch + 1}")