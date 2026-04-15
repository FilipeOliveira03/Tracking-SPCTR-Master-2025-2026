import os
import sys

caminho_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(caminho_raiz)

import random
import gc  # Importante para a faxina de memória
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from tapnet.tapnext.tapnext_torch import TAPNext
from torch.amp import GradScaler  # <-- Importação corrigida para sumir o warning
from torch.optim.lr_scheduler import LinearLR
import torch.nn.functional as F

from paths.get_path import *
from torch.optim import AdamW

MODEL_RES = [256, 256]


def get_random_sample(window_size=256, train_mode=True):
    type_tumor_list = get_type_tumor_list()
    number_video_list = get_number_video_list()

    if '2' in number_video_list:
        number_video_list.remove('2')

    random_tumor, random_video = random.randrange(len(type_tumor_list) - 1), random.randrange(
        len(number_video_list) - 1)

    while random_tumor == 0 and random_video == 0:
        random_tumor, random_video = random.randrange(len(type_tumor_list) - 1), random.randrange(
            len(number_video_list) - 1)

    raw_frames_path = get_raw_frames_path(random_tumor, random_video)
    ground_truth_csv_path = get_ground_truth_csv_path(random_tumor, random_video)

    frames_raw = sorted([f for f in os.listdir(raw_frames_path) if f.lower().endswith('.jpg')])
    points_coords = pd.read_csv(ground_truth_csv_path)
    points_coords.columns = points_coords.columns.str.strip()

    total_frames = len(frames_raw)
    total_rows = len(points_coords)
    limite_seguro = min(total_frames, total_rows)

    if limite_seguro <= window_size:
        return get_random_sample(window_size=window_size, train_mode=train_mode)

    start_frame = random.randint(0, limite_seguro - window_size - 1)

    frames_train_paths = frames_raw[start_frame: start_frame + window_size]
    frames_tensor = []

    orig_w, orig_h = Image.open(os.path.join(raw_frames_path, frames_train_paths[0])).size

    for frame_name in frames_train_paths:
        img_path = os.path.join(raw_frames_path, frame_name)
        img = Image.open(img_path).convert('RGB')

        img_resized = TF.resize(img, MODEL_RES)
        img_tensor = TF.to_tensor(img_resized)
        frames_tensor.append(img_tensor)

    frames_tensor = torch.stack(frames_tensor)

    points_coords = points_coords.iloc[start_frame: start_frame + window_size]

    x_coords = (points_coords['x'].values / orig_w) * MODEL_RES[0]
    y_coords = (points_coords['y'].values / orig_h) * MODEL_RES[1]

    coords_tensor = torch.tensor(np.stack([x_coords, y_coords], axis=-1), dtype=torch.float32)
    coords_tensor = coords_tensor.unsqueeze(1)

    vis_raw = points_coords['visibility'].values
    vis_mapped = np.where(vis_raw == 2, 1.0, 0.0)
    visibility_tensor = torch.tensor(vis_mapped, dtype=torch.float32).unsqueeze(1)

    if train_mode:
        frames_tensor, coords_tensor, visibility_tensor = apply_augmentations(
            frames_tensor,
            coords_tensor,
            visibility_tensor,
            image_size=MODEL_RES[0]
        )

    return frames_tensor, coords_tensor, visibility_tensor


def apply_augmentations(frames, coords, visibility, image_size=256):
    shift_x = random.randint(-image_size // 2, image_size // 2)
    shift_y = random.randint(-image_size // 2, image_size // 2)

    frames_aug = torch.roll(frames, shifts=(shift_y, shift_x), dims=(2, 3))

    coords_aug = coords.clone()
    coords_aug[..., 0] = (coords[..., 0] + shift_x) % image_size
    coords_aug[..., 1] = (coords[..., 1] + shift_y) % image_size

    return frames_aug, coords_aug, visibility


def tapnext_loss(pred_coords, target_coords, visibility_tensor):
    brute_error = F.huber_loss(pred_coords, target_coords, reduction='none')
    spacial_error = brute_error.mean(dim=-1)
    weights = torch.where(visibility_tensor == 1.0, 1.0, 0.2)
    error_final = spacial_error * weights
    return error_final.mean()


def generate_batches(num_batches=256, batch_size=1, window_size=256, is_training=True):
    for _ in range(num_batches):
        batch_frames = []
        batch_coords = []
        batch_vis = []

        for _ in range(batch_size):
            f, c, v = get_random_sample(window_size, is_training)
            batch_frames.append(f)
            batch_coords.append(c)
            batch_vis.append(v)

        yield (
            torch.stack(batch_frames),
            torch.stack(batch_coords),
            torch.stack(batch_vis)
        )


if __name__ == '__main__':
    ckpt_path = get_weights_tapnextpp()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TAPNext(image_size=MODEL_RES)

    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict({k.replace('tapnext.', ''): v for k, v in ckpt['state_dict'].items()})
    model.to(device)

    # === Freezing the layers
    for param in model.parameters():
        param.requires_grad = False

    parametros = list(model.parameters())
    for param in parametros[-30:]:
        param.requires_grad = True

    model.train()

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-5, weight_decay=1e-4)
    scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=100)
    scaler = GradScaler('cuda')

    epochs = 50
    iteracoes_por_epoca = 200

    window_size = 64

    for epoch in range(epochs):
        print(f"--- Epoch {epoch + 1}/{epochs} ---")
        loss_acumulada = 0.0

        gerador = generate_batches(num_batches=iteracoes_por_epoca, batch_size=1, window_size=window_size)

        for step, (frames, coords, vis) in enumerate(gerador):

            frames = frames.to(device)
            coords = coords.to(device)
            vis = vis.to(device)
            frames = frames.permute(0, 1, 3, 4, 2)

            x_inicial = coords[:, 0, :, 0]
            y_inicial = coords[:, 0, :, 1]
            t_inicial = torch.zeros_like(x_inicial)

            query_points = torch.stack([t_inicial, y_inicial, x_inicial], dim=-1)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred_coords = model(frames, query_points)[0]
                loss = tapnext_loss(pred_coords, coords, vis.squeeze(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_acumulada += loss.item()

            if (step + 1) % 10 == 0:
                print(f"Step [{step + 1}/{iteracoes_por_epoca}] | Loss: {loss.item():.4f}")

            del frames, coords, vis, query_points, pred_coords, loss
            gc.collect()
            torch.cuda.empty_cache()

        torch.save(model.state_dict(),
                   f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnext++_{epoch + 1}_ckpt.pth")