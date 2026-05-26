import os
import sys
import cv2
import pandas as pd
import torch
import numpy as np
import tqdm
from PIL import Image

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if root_path not in sys.path:
    sys.path.append(root_path)

from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from torch import nn

from paths.get_path import *

epoch = 25
ckpt_path = '/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_3lay_vishead_48frames_lightrollaug/tapnextpp_3_layers_25epochs_ckpt.pth'
probe_frames_folder = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames'
output_video_path = '/home/student/pythonproject_sem2/project_fixpoint/data/video/pork_belly/model_output/pork_belly_tapnextpp.mp4'

output_dir = os.path.dirname(output_video_path)
os.makedirs(output_dir, exist_ok=True)

MODEL_RES = (256, 256)
OUTPUT_RES = (2048, 1536)
NUMBER_TOTAL_FRAMES = 120

DROP_DISTANCE = 40.0
THAW_DISTANCE = 40.0
MAX_DROP_DISTANCE = 70.0

WINDOW_SIZE = 1024
STEP = WINDOW_SIZE - 20

INITIAL_FRAME = 1340
INITIAL_POINT_Y = 970.10
INITIAL_POINT_X = 1254.97

def load_frames(folder_path, model_res, start_frame=0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])
    frame_files = frame_files[start_frame:start_frame + NUMBER_TOTAL_FRAMES]

    frames_np = []

    print("Loading frames into memory...")
    for f in tqdm.tqdm(frame_files):
        img_path = os.path.join(folder_path, f)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_model = cv2.resize(img, model_res, interpolation=cv2.INTER_LINEAR)
        img_np = np.array(img_model, dtype=np.float32)
        img_np = (img_np / 127.5) - 1.0
        frames_np.append(img_np)

    video_tensor = torch.tensor(np.array(frames_np)).unsqueeze(0)
    return video_tensor, frame_files


def generate_first_single_query_point(y, x):
    point = [[0.0, float(y), float(x)]]
    query_point = torch.tensor(point, dtype=torch.float32).unsqueeze(0)
    return query_point


def generate_multi_query_points(coords_list):
    points = [[0.0, float(y), float(x)] for y, x in coords_list]
    return torch.tensor(points, dtype=torch.float32).unsqueeze(0)


def create_video(folder_path, frame_files, tracks, occluded, trail_tracks, trail_occluded, trail_starts,
                 trail_statics, eval_tracks, eval_occluded, output_path, fps=24, model_res=MODEL_RES,
                 output_res=OUTPUT_RES):
    w, h = output_res
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    num_points = tracks.shape[0]
    np.random.seed(42)

    scale_x = output_res[0] / model_res[0]
    scale_y = output_res[1] / model_res[1]

    # --- Configuração do diretório para salvar imagens a cada 20 frames ---
    output_dir = os.path.dirname(output_path)
    frames_save_dir = os.path.join(output_dir, "saved_frames")
    os.makedirs(frames_save_dir, exist_ok=True)

    print("Rendering video")
    for i in tqdm.tqdm(range(len(frame_files))):
        img_path = os.path.join(folder_path, frame_files[i])
        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

        # O texto do "frame: XXX" foi removido daqui

        for p in range(num_points):
            radius = 5
            color = (0, 255, 0)
            if not occluded[p, i]:
                x = int(tracks[p, i, 0] * scale_x)
                y = int(tracks[p, i, 1] * scale_y)
                cv2.circle(frame, (x, y), radius, color, -1)

        active_trail_points = []

        for t_idx in range(len(trail_starts)):
            drop_f, safe_f, static_x, static_y = trail_statics[t_idx]

            if drop_f <= i < safe_f:
                tx = int(static_x * scale_x)
                ty = int(static_y * scale_y)
                cv2.circle(frame, (tx, ty), radius, (255, 255, 255), -1)
                cv2.circle(frame, (tx, ty), radius, (0, 255, 0), 1)
                active_trail_points.append((tx, ty))

            elif i >= safe_f:
                rel_i = i - safe_f
                if trail_occluded[t_idx] is not None and not trail_occluded[t_idx][0, rel_i]:
                    tx = int(trail_tracks[t_idx][0, rel_i, 0] * scale_x)
                    ty = int(trail_tracks[t_idx][0, rel_i, 1] * scale_y)
                    cv2.circle(frame, (tx, ty), radius, (255, 255, 255), -1)
                    cv2.circle(frame, (tx, ty), radius, (0, 255, 0), 1)
                    active_trail_points.append((tx, ty))

        if not occluded[0, i]:
            px = int(tracks[0, i, 0] * scale_x)
            py = int(tracks[0, i, 1] * scale_y)
            active_trail_points.append((px, py))

        for k in range(1, len(active_trail_points)):
            prev_pt = active_trail_points[k - 1]
            curr_pt = active_trail_points[k]
            cv2.line(frame, prev_pt, curr_pt, (255, 0, 255), 2)

        # --- Guardar a imagem completa (com pontos e linha) de 20 em 20 frames ---
        if i % 20 == 0:
            frame_filename = os.path.join(frames_save_dir, f"frame_{INITIAL_FRAME + i:05d}.jpg")
            cv2.imwrite(frame_filename, frame)

        out.write(frame)

    out.release()
    print(f"Saved at: {output_path}")
    print(f"Snapshots saved in: {frames_save_dir}")


def run_tracking_only(model, video_tensor, query_points, chunk_size=32):
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
            total_frames = video_tensor.shape[1]

            first_chunk_size = min(chunk_size, total_frames)
            pred_tracks, track_logits, visible_logits, tracking_state = model(
                video=video_tensor[:, :first_chunk_size], query_points=query_points
            )

            pred_visible = visible_logits > 0
            out_tracks = [pred_tracks.cpu()]
            out_visible = [pred_visible.cpu()]

            for start_frame in tqdm.tqdm(range(first_chunk_size, total_frames, chunk_size),
                                         desc="Tracking blocks", leave=False):
                end_frame = min(start_frame + chunk_size, total_frames)
                curr_tracks, curr_track_logits, curr_visible_logits, tracking_state = model(
                    video=video_tensor[:, start_frame:end_frame],
                    state=tracking_state,
                )
                curr_visible = curr_visible_logits > 0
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

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    clean_state_dict = {}
    for k, v in state_dict.items():
        clean_key = k.replace('tapnext.', '')
        clean_state_dict[clean_key] = v

    model.load_state_dict(clean_state_dict, strict=True)
    print("Weights loaded successfully!")

    model.cuda()
    model.eval()

    video_tensor, frame_files = load_frames(probe_frames_folder, MODEL_RES, INITIAL_FRAME)
    video_tensor = video_tensor.cuda()

    first_img_path = os.path.join(probe_frames_folder, os.listdir(probe_frames_folder)[0])
    with Image.open(first_img_path) as img:
        orig_w, orig_h = img.size

    scale_y_model = MODEL_RES[0] / orig_h
    scale_x_model = MODEL_RES[1] / orig_w

    total_frames = video_tensor.shape[1]

    curr_y = INITIAL_POINT_Y * scale_y_model
    curr_x = INITIAL_POINT_X * scale_x_model

    points_to_track = [(curr_y, curr_x)]
    num_queries = len(points_to_track)

    list_tracks = []
    list_occluded = []

    print(f"\nTracking {num_queries} points: window {WINDOW_SIZE}, step {STEP}...")

    for start_idx in range(0, total_frames - 1, STEP):
        end_idx = start_idx + WINDOW_SIZE

        if end_idx > total_frames:
            end_idx = total_frames

        if end_idx - start_idx < 2:
            break

        print(f"Processing from: {start_idx} until {end_idx}")

        query_points = generate_multi_query_points(points_to_track).cuda()
        video_chunk = video_tensor[:, start_idx: end_idx]

        tracks_chunk, occluded_chunk = run_tracking_only(model, video_chunk, query_points)

        if end_idx < total_frames:
            list_tracks.append(tracks_chunk[:, :STEP])
            list_occluded.append(occluded_chunk[:, :STEP])

            points_to_track = []
            for q in range(num_queries):
                last_x = tracks_chunk[q, STEP, 0]
                last_y = tracks_chunk[q, STEP, 1]
                points_to_track.append((last_y, last_x))
        else:
            list_tracks.append(tracks_chunk)
            list_occluded.append(occluded_chunk)

    final_all_tracks = np.concatenate(list_tracks, axis=1)
    final_all_occluded = np.concatenate(list_occluded, axis=1)

    final_tracks = final_all_tracks[0:1]
    final_occluded = final_all_occluded[0:1]

    eval_tracks_list = [final_all_tracks[i:i + 1] for i in range(1, num_queries)]
    eval_occl_list = [final_all_occluded[i:i + 1] for i in range(1, num_queries)]

    print("Tracking done.")

    trail_tracks_list = []
    trail_occl_list = []
    trail_start_frames = []
    trail_static_frames = []

    scale_x_out = OUTPUT_RES[0] / MODEL_RES[0]
    scale_y_out = OUTPUT_RES[1] / MODEL_RES[1]

    dropped_points = []

    # 1. Colocar o ponto inicial no frame 0
    if not final_occluded[0, 0]:
        first_x = final_tracks[0, 0, 0]
        first_y = final_tracks[0, 0, 1]
        dropped_points.append(
            {'drop_frame': 0, 'x': first_x, 'y': first_y, 'thaw_frame': None})
        last_drop_x_scaled = first_x * scale_x_out
        last_drop_y_scaled = first_y * scale_y_out
    else:
        last_drop_x_scaled, last_drop_y_scaled = None, None

    # 2. Iterar pelos frames para dropar novos pontos ou descongelar existentes
    for i in range(1, total_frames):
        if final_occluded[0, i]:
            continue

        curr_x = final_tracks[0, i, 0]
        curr_y = final_tracks[0, i, 1]
        curr_x_scaled = curr_x * scale_x_out
        curr_y_scaled = curr_y * scale_y_out

        # Lógica de Dropar (Colocar novo ponto com máximo de distância)
        if last_drop_x_scaled is not None:
            dist_to_last_drop = np.sqrt(
                (curr_x_scaled - last_drop_x_scaled) ** 2 + (curr_y_scaled - last_drop_y_scaled) ** 2)

            if dist_to_last_drop >= DROP_DISTANCE:
                if dist_to_last_drop <= MAX_DROP_DISTANCE:
                    dropped_points.append(
                        {'drop_frame': i, 'x': curr_x, 'y': curr_y, 'thaw_frame': None})
                    last_drop_x_scaled = curr_x_scaled
                    last_drop_y_scaled = curr_y_scaled
                else:
                    last_drop_x_scaled = curr_x_scaled
                    last_drop_y_scaled = curr_y_scaled
        else:
            dropped_points.append(
                {'drop_frame': i, 'x': curr_x, 'y': curr_y, 'thaw_frame': None})
            last_drop_x_scaled = curr_x_scaled
            last_drop_y_scaled = curr_y_scaled

        # Lógica de Descongelar
        for dp in dropped_points:
            if dp['thaw_frame'] is None and dp['drop_frame'] < i:
                dist_to_frozen = np.sqrt((curr_x_scaled - (dp['x'] * scale_x_out)) ** 2 + (
                        curr_y_scaled - (dp['y'] * scale_y_out)) ** 2)

                # O ponto descongela quando o probe se afasta o suficiente
                if dist_to_frozen >= THAW_DISTANCE:
                    dp['thaw_frame'] = i

    print(f"Total de pontos gerados na trilha: {len(dropped_points)}")

    # 3. Executar o tracking para os pontos a partir do frame de descongelamento
    for dp in dropped_points:
        drop_frame = dp['drop_frame']
        qx = dp['x']
        qy = dp['y']
        safe_frame = dp['thaw_frame']

        if safe_frame is None or safe_frame >= total_frames:
            safe_frame = total_frames
            trail_start_frames.append(safe_frame)
            trail_static_frames.append((drop_frame, safe_frame, qx, qy))
            trail_tracks_list.append(None)
            trail_occl_list.append(None)
            continue

        q_tensor = generate_first_single_query_point(qy, qx).cuda()
        video_slice = video_tensor[:, safe_frame:]
        t_tracks, t_occl = run_tracking_only(model, video_slice, q_tensor)

        trail_tracks_list.append(t_tracks)
        trail_occl_list.append(t_occl)
        trail_start_frames.append(safe_frame)
        trail_static_frames.append((drop_frame, safe_frame, qx, qy))

    csv_output_path = output_video_path.replace('.mp4', '_predictions.csv')
    results = []

    for i in range(final_tracks.shape[1]):
        pred_x_scaled = final_tracks[0, i, 0] * scale_x_out
        pred_y_scaled = final_tracks[0, i, 1] * scale_y_out
        is_occluded = final_occluded[0, i]

        results.append({
            'point_id': 0,
            'frame': INITIAL_FRAME + i,
            'x': int(pred_x_scaled),
            'y': int(pred_y_scaled),
            'visibility': 1 if is_occluded else 2,
        })

    df_preds = pd.DataFrame(results)
    df_preds.to_csv(csv_output_path, index=False)
    print(f"Predictions saved on: {csv_output_path}")

    create_video(probe_frames_folder, frame_files, final_tracks, final_occluded, trail_tracks_list, trail_occl_list,
                 trail_start_frames, trail_static_frames, eval_tracks_list, eval_occl_list, output_video_path,
                 model_res=MODEL_RES, output_res=OUTPUT_RES)