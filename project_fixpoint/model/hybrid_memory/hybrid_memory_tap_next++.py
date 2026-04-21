import os
import cv2
import pandas as pd
import torch
import numpy as np
import tqdm
from PIL import Image

# TAPNet git repo imports
from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

from paths.get_path import *

import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# PRÓTESE DE MEMÓRIA DINÂMICA (TEMPLATE UPDATING)
# =====================================================================
class HybridMemoryProsthesis:
    def __init__(self, patch_size=31, search_radius=60, update_freq=15):
        self.patch_size = patch_size
        self.half_p = patch_size // 2
        self.search_radius = search_radius
        self.update_freq = update_freq

        # Agora guardamos múltiplos "recortes" ao longo do tempo
        self.templates = []
        self.max_templates = 5  # Guarda as últimas 5 boas memórias

    def extract_patch(self, frame_tensor, x, y):
        """ Função auxiliar para recortar o tumor de forma segura """
        x, y = int(x), int(y)
        _, _, H, W = frame_tensor.shape

        y_min, y_max = max(0, y - self.half_p), min(H, y + self.half_p + 1)
        x_min, x_max = max(0, x - self.half_p), min(W, x + self.half_p + 1)

        patch = frame_tensor[:, :, y_min:y_max, x_min:x_max].clone()
        # Se o recorte bater na borda e ficar mais pequeno, devolvemos None
        if patch.shape[2] != self.patch_size or patch.shape[3] != self.patch_size:
            return None

        patch = patch - patch.mean(dim=(-1, -2), keepdim=True)
        return patch

    def memorize(self, frame_tensor, x, y):
        """ Adiciona uma nova memória ao nosso buffer """
        frame_tensor = frame_tensor.permute(0, 3, 1, 2)
        patch = self.extract_patch(frame_tensor, x, y)

        if patch is not None:
            self.templates.append(patch)
            # Mantém apenas as memórias mais recentes para evitar encher a RAM
            if len(self.templates) > self.max_templates:
                self.templates.pop(0)

    def recall(self, current_frame, pred_x, pred_y):
        """ Tenta resgatar a posição usando a memória mais recente primeiro """
        if not self.templates:
            return float(pred_x), float(pred_y)

        current_frame = current_frame.permute(0, 3, 1, 2)
        pred_x, pred_y = int(pred_x), int(pred_y)
        _, _, H, W = current_frame.shape

        # Define a janela de procura (Search Window)
        y_min = max(0, min(H, pred_y - self.search_radius))
        y_max = max(0, min(H, pred_y + self.search_radius))
        x_min = max(0, min(W, pred_x - self.search_radius))
        x_max = max(0, min(W, pred_x + self.search_radius))

        search_window = current_frame[:, :, y_min:y_max, x_min:x_max].clone()
        search_window = search_window - search_window.mean(dim=(-1, -2), keepdim=True)

        # Procura usando a memória mais RECENTE (a última da lista)
        best_template = self.templates[-1]

        if search_window.shape[2] < best_template.shape[2] or search_window.shape[3] < best_template.shape[3]:
            return float(pred_x), float(pred_y)

        correlation = F.conv2d(search_window.float(), best_template.float())

        _, _, out_H, out_W = correlation.shape
        max_idx = torch.argmax(correlation)
        best_y = (max_idx // out_W).item()
        best_x = (max_idx % out_W).item()

        final_x = x_min + best_x + self.half_p
        final_y = y_min + best_y + self.half_p

        return float(final_x), float(final_y)


# =====================================================================


type_tumor_list = get_type_tumor_list()
number_video_list = get_number_video_list()

video_information = {
    f'{type_tumor_list[0]}_{number_video_list[1]}': {
        'initial_frame': 120,
        'initial_point_y': 700,
        'initial_point_x': 2034,
    },
    f'{type_tumor_list[0]}_{number_video_list[2]}': {
        'initial_frame': 67,
        'initial_point_y': 676,
        'initial_point_x': 2047,
    },
    f'{type_tumor_list[1]}_{number_video_list[1]}': {
        'initial_frame': 73,
        'initial_point_y': 50,
        'initial_point_x': 1435,
    },
    f'{type_tumor_list[1]}_{number_video_list[2]}': {
        'initial_frame': 9,
        'initial_point_y': 160,
        'initial_point_x': 1996,
    },
}

model_name = 'tapnextpp_hybrid_memory'

type_tumor_idx, video_idx = 0, 1

probe_frames_folder = get_raw_frames_path(type_tumor_idx, video_idx)
ckpt_path = get_weights_tapnextpp()
output_video_path = get_predictions_video_path(model_name, type_tumor_idx, video_idx)

output_dir = os.path.dirname(output_video_path)
os.makedirs(output_dir, exist_ok=True)

MODEL_RES = (256, 256)
OUTPUT_RES = (2048, 1536)
NUMBER_TOTAL_FRAMES = 1000
POINT_MARKING_RANGE = 20
window_size = 1024
step = window_size - 20

# ==== AQUI: As variáveis extraem dinamicamente os valores corretos ====
INITIAL_FRAME = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}']['initial_frame']
initial_point_y = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
    'initial_point_y']
initial_point_x = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
    'initial_point_x']


def load_frames(folder_path, model_res, output_res, start_frame=0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])

    # ==== AQUI: O PyTorch corta o vídeo exatamente no 'start_frame' (INITIAL_FRAME) ====
    frame_files = frame_files[start_frame:start_frame + NUMBER_TOTAL_FRAMES]

    frames_np = []
    frames_orig = []

    for f in frame_files:
        img_path = os.path.join(folder_path, f)
        img = Image.open(img_path).convert('RGB')

        img_out = img.resize(output_res, Image.Resampling.BILINEAR)
        frames_orig.append(np.array(img_out))

        img_model = img.resize(model_res, Image.Resampling.BILINEAR)
        img_np = np.array(img_model, dtype=np.float32)
        img_np = (img_np / 127.5) - 1.0
        frames_np.append(img_np)

    video_tensor = torch.tensor(np.array(frames_np)).unsqueeze(0)
    return video_tensor, frames_orig


def generate_first_single_query_point(y, x):
    point = [[0.0, float(y), float(x)]]
    query_point = torch.tensor(point, dtype=torch.float32).unsqueeze(0)
    return query_point


def create_video(frames, tracks, occluded, output_path, fps=24, model_res=MODEL_RES, output_res=OUTPUT_RES):
    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    num_points = tracks.shape[0]
    np.random.seed(42)

    scale_x = output_res[0] / model_res[0]
    scale_y = output_res[1] / model_res[1]

    print(f"Generating frames...")
    for i in tqdm.tqdm(range(len(frames))):
        frame = frames[i].copy()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.putText(frame, f'frame: {INITIAL_FRAME + i}', (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        for p in range(num_points):
            radius = 5
            color = (0, 255, 0)

            # O ponto é desenhado sempre, forçando a visibilidade para a nossa análise
            x = int(tracks[p, i, 0] * scale_x)
            y = int(tracks[p, i, 1] * scale_y)
            cv2.circle(frame, (x, y), radius, color, -1)

        out.write(frame)

    out.release()
    print(f"Saved on: {output_path}")


def run_tracking_only(model, video_tensor, query_points):
    # A memória já não precisa do update_freq, ela vai ser ativada por gatilho!
    memory_module = HybridMemoryProsthesis(patch_size=31, search_radius=60)

    start_y, start_x = query_points[0, 0, 1].item(), query_points[0, 0, 2].item()
    memory_module.memorize(video_tensor[:, 0], start_x, start_y)

    was_occluded = False
    last_good_x = start_x
    last_good_y = start_y

    # === O NOSSO BUFFER DE SEGURANÇA (Viagem no tempo) ===
    # Vai guardar os dados no formato: (indice_do_frame, x, y)
    history_buffer = []
    frames_de_seguranca = 5  # Quantos frames voltamos atrás para evitar a "sombra" da ferramenta
    # =====================================================

    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
            pred_tracks, track_logits, visible_logits, tracking_state = model(
                video=video_tensor[:, :1], query_points=query_points
            )

            pred_visible = visible_logits > 0
            out_tracks = [pred_tracks.cpu()]
            out_visible = [pred_visible.cpu()]

            for frame in tqdm.tqdm(range(1, video_tensor.shape[1]), desc="Tracking frames"):
                (
                    curr_tracks,
                    curr_track_logits,
                    curr_visible_logits,
                    tracking_state,
                ) = model(
                    video=video_tensor[:, frame: frame + 1],
                    state=tracking_state,
                )

                curr_visible = curr_visible_logits > 0

                # ==============================================================
                # LÓGICA BASEADA EM EVENTOS (O SEU GATILHO)
                # ==============================================================
                if not curr_visible:
                    # ESTADO 2: OCLUÍDO
                    if not was_occluded:
                        # EVENTO: O BISTURI ACABOU DE TAPAR O TUMOR NESTE EXATO FRAME!
                        # Vamos ao passado buscar a "Fotografia Perfeita"
                        if len(history_buffer) >= frames_de_seguranca:
                            safe_frame_idx, safe_x, safe_y = history_buffer[-frames_de_seguranca]
                        elif len(history_buffer) > 0:
                            safe_frame_idx, safe_x, safe_y = history_buffer[0]  # Pega o mais antigo disponível
                        else:
                            safe_frame_idx, safe_x, safe_y = 0, start_x, start_y

                        # Tira a fotografia àquele frame intocável do passado!
                        memory_module.memorize(video_tensor[:, safe_frame_idx], safe_x, safe_y)

                    # Congela o ponto no ecrã e limpa o buffer (porque estamos no escuro)
                    curr_tracks[0, 0, 0, 0] = last_good_x
                    curr_tracks[0, 0, 0, 1] = last_good_y
                    was_occluded = True
                    history_buffer.clear()

                elif curr_visible and was_occluded:
                    # ESTADO 3: ACABOU DE SER DESTAPADO!
                    pred_x = curr_tracks[0, 0, 0, 0].item()
                    pred_y = curr_tracks[0, 0, 0, 1].item()

                    # Pede ajuda à memória (que agora tem a fotografia de há instantes atrás)
                    fixed_x, fixed_y = memory_module.recall(video_tensor[:, frame], pred_x, pred_y)

                    curr_tracks[0, 0, 0, 0] = fixed_x
                    curr_tracks[0, 0, 0, 1] = fixed_y

                    last_good_x = fixed_x
                    last_good_y = fixed_y
                    was_occluded = False

                    # Começa a encher o buffer de histórico novamente
                    history_buffer.append((frame, fixed_x, fixed_y))

                else:
                    # ESTADO 1: VISÍVEL E ESTÁVEL
                    last_good_x = curr_tracks[0, 0, 0, 0].item()
                    last_good_y = curr_tracks[0, 0, 0, 1].item()

                    # Guarda este momento no buffer de segurança silenciosamente
                    history_buffer.append((frame, last_good_x, last_good_y))

                    # Não deixamos o buffer ficar infinito para poupar memória (limite de 10)
                    if len(history_buffer) > 10:
                        history_buffer.pop(0)
                # ==============================================================

                out_tracks.append(curr_tracks.cpu())
                out_visible.append(curr_visible.cpu())

            tracks = torch.cat(out_tracks, dim=1).transpose(1, 2)
            visible = torch.cat(out_visible, dim=1).transpose(1, 2)
            occluded = ~(visible.squeeze(-1))

            return tracks.numpy()[0, ..., ::-1], occluded.numpy()[0]

if __name__ == "__main__":
    print("Initializing model")
    model = TAPNext(image_size=(256, 256))
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict({k.replace('tapnext.', ''): v for k, v in ckpt['state_dict'].items()})
    model.cuda()

    print("Loading Frames")
    # ==== AQUI: A função recebe o INITIAL_FRAME dinamicamente ====
    video_tensor, orig_frames = load_frames(probe_frames_folder, MODEL_RES, OUTPUT_RES, INITIAL_FRAME)
    video_tensor = video_tensor.cuda()

    first_img_path = os.path.join(probe_frames_folder, os.listdir(probe_frames_folder)[0])
    with Image.open(first_img_path) as img:
        orig_w, orig_h = img.size

    scale_y_model = MODEL_RES[0] / orig_h
    scale_x_model = MODEL_RES[1] / orig_w

    total_frames = video_tensor.shape[1]

    list_tracks = []
    list_occluded = []

    curr_y = initial_point_y * scale_y_model
    curr_x = initial_point_x * scale_x_model

    print(f"\nTracking: window {window_size}, step {step}...")

    for start_idx in range(0, total_frames - 1, step):
        end_idx = start_idx + window_size

        if end_idx > total_frames:
            end_idx = total_frames

        if end_idx - start_idx < 2:
            break

        print(f"processing from: {start_idx} until {end_idx}")

        query_points = generate_first_single_query_point(curr_y, curr_x).cuda()

        video_chunk = video_tensor[:, start_idx: end_idx]

        tracks_chunk, occluded_chunk = run_tracking_only(model, video_chunk, query_points)

        if end_idx < total_frames:
            list_tracks.append(tracks_chunk[:, :step])
            list_occluded.append(occluded_chunk[:, :step])

            last_point = tracks_chunk[0, step]
            curr_x, curr_y = last_point[0], last_point[1]
        else:
            list_tracks.append(tracks_chunk)
            list_occluded.append(occluded_chunk)

    final_tracks = np.concatenate(list_tracks, axis=1)
    final_occluded = np.concatenate(list_occluded, axis=1)

    print(f"Tracking done.")

    csv_output_path = output_video_path.replace('.mp4', '_predictions.csv')
    results = []

    scale_x = OUTPUT_RES[0] / MODEL_RES[0]
    scale_y = OUTPUT_RES[1] / MODEL_RES[1]

    for i in range(final_tracks.shape[1]):
        pred_x_scaled = final_tracks[0, i, 0] * scale_x
        pred_y_scaled = final_tracks[0, i, 1] * scale_y

        is_occluded = final_occluded[0, i]

        results.append({
            'point_id': 0,
            'frame': INITIAL_FRAME + i,
            'x': int(pred_x_scaled),
            'y': int(pred_y_scaled),
            'visibility': 1,
        })

    df_preds = pd.DataFrame(results)
    df_preds.to_csv(csv_output_path, index=False)
    print(f"Predictions saved on: {csv_output_path}")

    create_video(orig_frames, final_tracks, final_occluded, output_video_path,
                 model_res=MODEL_RES, output_res=OUTPUT_RES)