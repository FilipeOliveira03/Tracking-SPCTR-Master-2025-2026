import os
import sys

caminho_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(caminho_raiz)

import random
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from tapnet.tapnext.tapnext_torch import TAPNext
from torch.amp import GradScaler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import torch.nn.functional as F
import torch.nn as nn

from paths.get_path import *
from torch.optim import AdamW
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

MODEL_RES = [256, 256]


class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, lora_alpha=16, lora_dropout=0.05):
        super().__init__()
        self.base_layer = base_layer

        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_A = nn.Parameter(torch.zeros((r, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r)))

        self.scaling = lora_alpha / r
        self.dropout = nn.Dropout(p=lora_dropout)

        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self):
        return self.base_layer.weight + (self.lora_B @ self.lora_A) * self.scaling

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        base_output = self.base_layer(x)
        lora_output = F.linear(self.dropout(x), self.lora_A)
        lora_output = F.linear(lora_output, self.lora_B) * self.scaling
        return base_output + lora_output


def inject_lora(module, r=8, prefix=""):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name

        if "vit" in name.lower():
            continue

        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r))
        elif isinstance(child, nn.ModuleList):
            for i in range(len(child)):
                if isinstance(child[i], nn.Linear):
                    child[i] = LoRALinear(child[i], r=r)
                else:
                    inject_lora(child[i], r=r, prefix=f"{full_name}.{i}")
        else:
            inject_lora(child, r=r, prefix=full_name)


def get_random_sample(window_size=32, train_mode=True):
    alvo_span_frames = 1024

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

    span_real = min(alvo_span_frames, limite_seguro)
    passo = max(1, span_real // window_size)
    tamanho_recorte = window_size * passo

    if limite_seguro <= tamanho_recorte:
        return get_random_sample(window_size=window_size, train_mode=train_mode)

    start_frame = random.randint(0, limite_seguro - tamanho_recorte - 1)
    frames_train_paths = frames_raw[start_frame: start_frame + tamanho_recorte: passo][:window_size]

    frames_tensor = []
    orig_w, orig_h = Image.open(os.path.join(raw_frames_path, frames_train_paths[0])).size

    for frame_name in frames_train_paths:
        img_path = os.path.join(raw_frames_path, frame_name)
        img = Image.open(img_path).convert('RGB')
        img_resized = TF.resize(img, MODEL_RES)
        img_tensor = TF.to_tensor(img_resized)
        frames_tensor.append(img_tensor)

    frames_tensor = torch.stack(frames_tensor)

    points_coords = points_coords.iloc[start_frame: start_frame + tamanho_recorte: passo].iloc[:window_size]

    x_coords = (points_coords['x'].values / orig_w) * MODEL_RES[0]
    y_coords = (points_coords['y'].values / orig_h) * MODEL_RES[1]

    coords_tensor = torch.tensor(np.stack([x_coords, y_coords], axis=-1), dtype=torch.float32).unsqueeze(1)

    vis_raw = points_coords['visibility'].values
    vis_mapped = np.where(vis_raw == 2, 1.0, 0.0)
    visibility_tensor = torch.tensor(vis_mapped, dtype=torch.float32).unsqueeze(1)

    if train_mode:
        frames_tensor, coords_tensor, visibility_tensor = apply_augmentations(frames_tensor, coords_tensor,
                                                                              visibility_tensor,
                                                                              image_size=MODEL_RES[0])

    return frames_tensor, coords_tensor, visibility_tensor


def apply_augmentations(frames, coords, visibility, image_size=256):
    shift_x = random.randint(0, image_size - 1)
    shift_y = random.randint(0, image_size - 1)

    frames_aug = torch.roll(frames, shifts=(shift_y, shift_x), dims=(2, 3))

    coords_aug = coords.clone()
    coords_aug[..., 0] = (coords[..., 0] + shift_x) % image_size
    coords_aug[..., 1] = (coords[..., 1] + shift_y) % image_size

    return frames_aug, coords_aug, visibility


def tapnext_loss(pred_coords, pred_vis_logits, target_coords, target_visibility):
    brute_error = F.huber_loss(pred_coords, target_coords, reduction='none')
    spacial_error = brute_error.mean(dim=-1)
    weights = torch.where(target_visibility == 1.0, 1.0, 0.2)
    coord_loss = (spacial_error * weights).mean()

    vis_loss = F.binary_cross_entropy_with_logits(pred_vis_logits, target_visibility)

    return coord_loss + (vis_loss * 10.0)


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
    # Define o caminho para o ficheiro JAX (podes usar a tua função get_weights se ela retornar o .npz)
    ckpt_path = 'bootstapnext_ckpt.npz'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Initializing model...")
    model = TAPNext(image_size=MODEL_RES)

    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    # Carrega os pesos JAX originais para a estrutura
    model = restore_model_from_jax_checkpoint(model, ckpt_path)

    # Congela o cérebro base inteiro
    for param in model.parameters():
        param.requires_grad = False

    print("Injetando LoRA nas camadas Lineares...")
    inject_lora(model, r=8)

    model.to(device)

    # Modo eval global para proteger normalizações
    model.eval()

    # Destranca apenas os módulos LoRA para treino
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.train()

    parametros_treinaveis = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = AdamW(parametros_treinaveis, lr=2e-5, weight_decay=1e-4)

    epochs = 50
    iterations_per_epoch = 200
    total_steps = epochs * iterations_per_epoch

    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=100)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - 100)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[100])

    scaler = GradScaler('cuda')

    window_size = 10
    acumulacao_passos = 4
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        print(f"--- Epoch {epoch + 1}/{epochs} ---")
        loss_acumulada = 0.0

        gerador = generate_batches(num_batches=iterations_per_epoch, batch_size=1, window_size=window_size)

        for step, (frames, coords, vis) in enumerate(gerador):

            frames = frames.to(device)
            coords = coords.to(device)
            vis = vis.to(device)
            frames = frames.permute(0, 1, 3, 4, 2)

            x_inicial = coords[:, 0, :, 0]
            y_inicial = coords[:, 0, :, 1]
            t_inicial = torch.zeros_like(x_inicial)

            query_points = torch.stack([t_inicial, y_inicial, x_inicial], dim=-1)

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(frames, query_points)
                pred_coords = outputs[0]
                pred_vis_logits = outputs[1]

                loss = tapnext_loss(pred_coords, pred_vis_logits, coords, vis.squeeze(-1))
                loss = loss / acumulacao_passos

            scaler.scale(loss).backward()

            if (step + 1) % acumulacao_passos == 0 or (step + 1) == iterations_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            loss_real = loss.item() * acumulacao_passos
            loss_acumulada += loss_real

            if (step + 1) % 10 == 0:
                print(f"Step [{step + 1}/{iterations_per_epoch}] | Loss: {loss_real:.4f}")

        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(),
                       f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/bootstapnext_{epoch + 1}_ckpt.pth")