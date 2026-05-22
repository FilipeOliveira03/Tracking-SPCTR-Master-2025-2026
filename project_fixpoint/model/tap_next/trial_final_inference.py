import os
import cv2
import pandas as pd
import torch
import numpy as np
import tqdm
from PIL import Image

from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from torch import nn

import sys

sys.path.append("/home/student/pythonproject_sem2/project_fixpoint")

from paths.get_path import *

type_tumor_list = get_type_tumor_list()
number_video_list = get_number_video_list()

video_information = {
    f'{type_tumor_list[0]}_{number_video_list[1]}': {  # large_round_specimen
        'initial_frame': 980,
        'initial_point_y': 897,
        'initial_point_x': 1240,
        'point_1': {'y': 1137.56, 'x': 1266.52},
        'point_2': {'y': 927.75, 'x': 762.22},
        'point_3': {'y': 744.90, 'x': 802.64},
        'point_4': {'y': 644.81, 'x': 1124.08},
        'point_5': {'y': 1109.26, 'x': 878.29},
    },
    f'{type_tumor_list[1]}_{number_video_list[1]}': {  # small_specimen
        'initial_frame': 413,
        'initial_point_y': 636,
        'initial_point_x': 1112,
        'point_1': {'y': 540.87, 'x': 1289.04},
        'point_2': {'y': 818.88, 'x': 1270.47},
        'point_3': {'y': 732.74, 'x': 1000.44},
        'point_4': {'y': 561.01, 'x': 982.81},
        'point_5': {'y': 729.95, 'x': 1461.78},
    },
    f'{type_tumor_list[0]}_{number_video_list[2]}': {
        'initial_frame': 67,
        'initial_point_y': 676,
        'initial_point_x': 2047,
    },
    f'{type_tumor_list[1]}_{number_video_list[2]}': {
        'initial_frame': 9,
        'initial_point_y': 160,
        'initial_point_x': 1996,
    },
}

epochs = [25]

for epk in epochs:
    print(epk)
    for i in [0]:
        print(i)

        model_name = 'tapnextpp_3lay_vishead_48frames_lightrollaug'
        epoch = epk
        ckpt_path = get_finetunning_weights_tapnext(model_name, epoch, layers='3_layers')

        type_tumor_idx, video_idx = i, 1

        probe_frames_folder = get_raw_frames_path(type_tumor_idx, video_idx)
        output_video_path = get_predictions_video_path(model_name, type_tumor_idx, video_idx, epoch)

        output_dir = os.path.dirname(output_video_path)
        os.makedirs(output_dir, exist_ok=True)

        MODEL_RES = (256, 256)
        OUTPUT_RES = (2048, 1536)
        NUMBER_TOTAL_FRAMES = 1000


        DROP_DISTANCE = 40.0
        THAW_DISTANCE = 40.0
        MAX_DROP_DISTANCE = 70.0

        window_size = 1024
        step = window_size - 20

        INITIAL_FRAME = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
            'initial_frame']
        initial_point_y = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
            'initial_point_y']
        initial_point_x = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
            'initial_point_x']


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

            print("Rendering video")
            for i in tqdm.tqdm(range(len(frame_files))):
                img_path = os.path.join(folder_path, frame_files[i])
                frame = cv2.imread(img_path)
                frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

                cv2.putText(frame, f'frame: {INITIAL_FRAME + i}', (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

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

                out.write(frame)

            out.release()
            print(f"Saved at: {output_path}")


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

            print("Initializing TAPNext model")
            model = TAPNext(image_size=(256, 256))
            ckpt = torch.load(ckpt_path, map_location='cpu')

            state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            clean_state_dict = {k.replace('tapnext.', ''): v for k, v in state_dict.items()}

            model.load_state_dict(clean_state_dict, strict=True)
            print("TAPNext weights loaded successfully!")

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

            curr_y = initial_point_y * scale_y_model
            curr_x = initial_point_x * scale_x_model
            points_to_track = [(curr_y, curr_x)]

            num_queries = len(points_to_track)
            list_tracks = []
            list_occluded = []

            print(f"\nTracking Probe: window {window_size}, step {step}...")
            for start_idx in range(0, total_frames - 1, step):
                end_idx = min(start_idx + window_size, total_frames)
                if end_idx - start_idx < 2:
                    break

                query_points = generate_multi_query_points(points_to_track).cuda()
                video_chunk = video_tensor[:, start_idx: end_idx]
                tracks_chunk, occluded_chunk = run_tracking_only(model, video_chunk, query_points)

                if end_idx < total_frames:
                    list_tracks.append(tracks_chunk[:, :step])
                    list_occluded.append(occluded_chunk[:, :step])
                    points_to_track = []
                    for q in range(num_queries):
                        last_x = tracks_chunk[q, step, 0]
                        last_y = tracks_chunk[q, step, 1]
                        points_to_track.append((last_y, last_x))
                else:
                    list_tracks.append(tracks_chunk)
                    list_occluded.append(occluded_chunk)

            final_all_tracks = np.concatenate(list_tracks, axis=1)
            final_all_occluded = np.concatenate(list_occluded, axis=1)
            final_tracks = final_all_tracks[0:1]
            final_occluded = final_all_occluded[0:1]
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

                        # O ponto descongela quando o probe se afasta o suficiente (120 píxeis)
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

            create_video(probe_frames_folder, frame_files, final_tracks, final_occluded,
                         trail_tracks_list, trail_occl_list, trail_start_frames, trail_static_frames,
                         [], [], output_video_path, fps=24, model_res=MODEL_RES,
                         output_res=OUTPUT_RES)