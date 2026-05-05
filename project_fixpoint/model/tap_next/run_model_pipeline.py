import os
import sys

from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
caminho_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(caminho_raiz)

import random
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from tapnet.tapnext.tapnext_torch import TAPNext
import torch.nn.functional as F
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from paths.get_path import *

MODEL_RES = [256, 256]


def get_random_sample(window_size=32, train_mode=True, force_tumor_idx=None, force_video_idx=None):
    alvo_span_frames = 1024

    type_tumor_list = get_type_tumor_list()
    number_video_list = get_number_video_list()

    if '1' in number_video_list:
        number_video_list.remove('1')


    # Lógica de seleção: usar os índices forçados se fornecidos (para validação), senão aleatório
    if force_tumor_idx is not None and force_video_idx is not None:
        random_tumor = force_tumor_idx
        random_video = force_video_idx
    else:

        if '0' in number_video_list:
            number_video_list.remove('0')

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
        return get_random_sample(window_size=window_size, train_mode=train_mode,
                                 force_tumor_idx=force_tumor_idx, force_video_idx=force_video_idx)

    # GARANTIA: O start_frame TEM de ter o probe visível (visibility == 2 no CSV)
    valid_start = False
    tentativas = 0
    while not valid_start and tentativas < 50:
        start_frame = random.randint(0, limite_seguro - tamanho_recorte - 1)
        if points_coords['visibility'].iloc[start_frame] == 2:
            valid_start = True
        tentativas += 1

    frames_train_paths = frames_raw[start_frame: start_frame + tamanho_recorte: passo][:window_size]

    frames_tensor = []
    orig_w, orig_h = Image.open(os.path.join(raw_frames_path, frames_train_paths[0])).size

    for frame_name in frames_train_paths:
        img_path = os.path.join(raw_frames_path, frame_name)
        img = Image.open(img_path).convert('RGB')
        img_resized = TF.resize(img, MODEL_RES)

        img_tensor = TF.to_tensor(img_resized)
        img_tensor = (img_tensor * 2.0) - 1.0

        frames_tensor.append(img_tensor)

    frames_tensor = torch.stack(frames_tensor)

    points_coords = points_coords.iloc[start_frame: start_frame + tamanho_recorte: passo].iloc[:window_size]

    x_coords = (points_coords['x'].values / orig_w) * MODEL_RES[0]
    y_coords = (points_coords['y'].values / orig_h) * MODEL_RES[1]

    coords_tensor = torch.tensor(np.stack([y_coords, x_coords], axis=-1), dtype=torch.float32).unsqueeze(1)

    vis_raw = points_coords['visibility'].values
    vis_mapped = np.where(vis_raw == 2, 1.0, 0.0)
    visibility_tensor = torch.tensor(vis_mapped, dtype=torch.float32).unsqueeze(1)

    if train_mode:
        frames_tensor, coords_tensor, visibility_tensor = apply_augmentations(frames_tensor, coords_tensor,
                                                                              visibility_tensor,
                                                                              image_size=MODEL_RES[0])

    return frames_tensor, coords_tensor, visibility_tensor


def apply_augmentations(frames, coords, visibility, image_size=256):
    shift_x = random.randint(-40, 40)
    shift_y = random.randint(-40, 40)

    # Translação real com preenchimento em vez do efeito roll
    frames_aug = TF.affine(frames, angle=0, translate=(shift_x, shift_y), scale=1.0, shear=0)

    coords_aug = coords.clone()
    coords_aug[..., 0] += shift_y
    coords_aug[..., 1] += shift_x

    # Verifica se a nova coordenada saiu do ecrã após a translação
    out_of_bounds = (coords_aug[..., 0] < 0) | (coords_aug[..., 0] >= image_size) | \
                    (coords_aug[..., 1] < 0) | (coords_aug[..., 1] >= image_size)

    visibility_aug = visibility.clone()
    # Se saiu do ecrã, fica ocluída
    visibility_aug[out_of_bounds] = 0.0

    # Trancar as coordenadas dentro dos limites (mesmo ocluídas) para não dar erro
    coords_aug[..., 0] = torch.clamp(coords_aug[..., 0], 0, image_size - 1)
    coords_aug[..., 1] = torch.clamp(coords_aug[..., 1], 0, image_size - 1)

    return frames_aug, coords_aug, visibility_aug


def tapnext_loss(pred_coords, pred_vis_logits, target_coords, target_visibility):
    huber_loss = F.huber_loss(pred_coords, target_coords, reduction='none').mean(dim=-1)

    # Peso 0 para frames ocluídos, a loss da coordenada não deve ser penalizada se não o vemos
    weights = torch.where(target_visibility.squeeze(-1) == 1.0, 1.0, 0.0)

    coord_loss = (huber_loss * weights).mean() * 0.1
    vis_loss = F.binary_cross_entropy_with_logits(pred_vis_logits, target_visibility)
    return coord_loss + vis_loss


def generate_batches(num_videos=256, batch_size=1, window_size=256, is_training=True):
    for _ in range(num_videos):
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


# Novo gerador focado APENAS na validação
def generate_val_batches(num_videos=20, batch_size=1, window_size=48):
    for _ in range(num_videos):
        batch_frames = []
        batch_coords = []
        batch_vis = []

        for _ in range(batch_size):
            # Forçamos train_mode=False e os índices específicos que pediste
            f, c, v = get_random_sample(window_size, train_mode=False, force_tumor_idx=1, force_video_idx=0)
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
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict({k.replace('tapnext.', ''): v for k, v in ckpt['state_dict'].items()})

    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if "coordinate_head" in name or "visible_head" in name:
            param.requires_grad = True

    layers_unfroze = 10

    frozen_params = [name for name, param in model.named_parameters() if not param.requires_grad]

    modules_backbone = []
    for name in frozen_params:
        layer_name = name.rsplit('.', 1)[0] if '.' in name else name
        if layer_name not in modules_backbone:
            modules_backbone.append(layer_name)

    target_modules = modules_backbone[-layers_unfroze:]

    for name, param in model.named_parameters():
        layer_name = name.rsplit('.', 1)[0] if '.' in name else name
        if layer_name in target_modules:
            param.requires_grad = True

    model.to(device)

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = AdamW(trainable_params, lr=1e-4, weight_decay=1e-3)
    scaler = GradScaler('cuda')

    epochs = 100
    iterations_per_epoch = 200
    val_iterations = 20  # Número de batches que avaliamos no final de cada época
    window_size = 48
    total_steps = epochs * iterations_per_epoch

    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=100)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - 250)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[100])

    # Variável para rastrear a melhor loss de validação
    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()  # Garante que o modelo está em modo de treino
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        loss_acumulada = 0.0

        gerador = generate_batches(num_videos=iterations_per_epoch, batch_size=1, window_size=window_size)

        for step, (frames, coords, vis) in enumerate(gerador):

            frames = frames.to(device)
            coords = coords.to(device)
            vis = vis.to(device)
            frames = frames.permute(0, 1, 3, 4, 2)

            y_inicial = coords[:, 0, :, 0]
            x_inicial = coords[:, 0, :, 1]
            t_inicial = torch.zeros_like(x_inicial)

            query_points = torch.stack([t_inicial, y_inicial, x_inicial], dim=-1)

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred_coords, track_features, pred_vis_logits, _ = model(frames, query_points)

                loss_val = tapnext_loss(pred_coords, pred_vis_logits, coords, vis.unsqueeze(-1))

            scaler.scale(loss_val).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            loss_real = loss_val.item()
            loss_acumulada += loss_real

            if (step + 1) % 10 == 0:
                print(f"Step [{step + 1}/{iterations_per_epoch}] | Train Loss: {loss_real:.4f}")

            del frames, coords, vis, query_points, pred_coords, track_features, pred_vis_logits, loss_val

        # -------------------------------------------------------------
        # INÍCIO DO BLOCO DE VALIDAÇÃO
        # -------------------------------------------------------------
        model.eval()  # Coloca o modelo em modo de avaliação (desliga dropout, fixa batchnorms, etc)
        val_loss_acumulada = 0.0

        gerador_val = generate_val_batches(num_videos=val_iterations, batch_size=1, window_size=window_size)

        with torch.no_grad():  # Desliga o cálculo de gradientes para poupar memória e tempo
            for step_val, (frames_v, coords_v, vis_v) in enumerate(gerador_val):
                frames_v = frames_v.to(device).permute(0, 1, 3, 4, 2)
                coords_v = coords_v.to(device)
                vis_v = vis_v.to(device)

                y_inicial_v = coords_v[:, 0, :, 0]
                x_inicial_v = coords_v[:, 0, :, 1]
                t_inicial_v = torch.zeros_like(x_inicial_v)

                query_points_v = torch.stack([t_inicial_v, y_inicial_v, x_inicial_v], dim=-1)

                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    pred_coords_v, _, pred_vis_logits_v, _ = model(frames_v, query_points_v)
                    v_loss = tapnext_loss(pred_coords_v, pred_vis_logits_v, coords_v, vis_v.unsqueeze(-1))

                val_loss_acumulada += v_loss.item()

                del frames_v, coords_v, vis_v, query_points_v, pred_coords_v, pred_vis_logits_v, v_loss

        avg_train_loss = loss_acumulada / iterations_per_epoch
        avg_val_loss = val_loss_acumulada / val_iterations

        print(
            f"\n--> Resumo da Época {epoch + 1}: Train Loss Média = {avg_train_loss:.4f} | Val Loss Média = {avg_val_loss:.4f}")

        # Guarda o modelo SEMPRE que a validação for melhor que a anterior
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path_best = f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_{layers_unfroze}_layers_best_ckpt.pth"
            torch.save(model.state_dict(), save_path_best)
            print(f"*** NOVO MELHOR MODELO GUARDADO! (Val Loss desceu para {best_val_loss:.4f}) ***")
        # -------------------------------------------------------------

    # Guarda sempre a última época por segurança
    save_path_final = f"/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_{layers_unfroze}_layers_final_epoch100_ckpt.pth"
    torch.save(model.state_dict(), save_path_final)
    print(f"\nTreino concluído. Modelo final guardado em: {save_path_final}")