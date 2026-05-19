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
from torch import nn

from paths.get_path import *

type_tumor_list = get_type_tumor_list()

number_video_list = get_number_video_list()

video_information = {
    f'{type_tumor_list[0]}_{number_video_list[1]}': {  # large_round_specimen
        'initial_frame': 980,
        'initial_point_y': 897,
        'initial_point_x': 1240,
        'point_1': {
            'y': 1137.56,
            'x': 1266.52,
        },
        'point_2': {
            'y': 927.75,
            'x': 762.22,
        },
        'point_3': {
            'y': 744.90,
            'x': 802.64,
        },
        'point_4': {
            'y': 644.81,
            'x': 1124.08,
        },
        'point_5': {
            'y': 1109.26,
            'x': 878.29,
        },
    },
    f'{type_tumor_list[1]}_{number_video_list[1]}': {  # small_specimen
        'initial_frame': 413,
        'initial_point_y': 636,
        'initial_point_x': 1112,
        'point_1': {
            'y': 540.87,
            'x': 1289.04,
        },
        'point_2': {
            'y': 818.88,
            'x': 1270.47,
        },
        'point_3': {
            'y': 732.74,
            'x': 1000.44,
        },
        'point_4': {
            'y': 561.01,
            'x': 982.81,
        },
        'point_5': {
            'y': 729.95,
            'x': 1461.78,
        },
    },
    f'{type_tumor_list[0]}_{number_video_list[2]}': {  # large_round_specimen
        'initial_frame': 67,
        'initial_point_y': 676,
        'initial_point_x': 2047,
    },
    f'{type_tumor_list[1]}_{number_video_list[2]}': {  # small_specimen
        'initial_frame': 9,
        'initial_point_y': 160,
        'initial_point_x': 1996,
    },

}

epochs = [75]
#epochs = ['BEST']

for epk in epochs:
    print(epk)
    for i in range(2):
        print(i)

        model_name = 'tapnextpp_visible_head_only'

        epoch = epk
        ckpt_path = get_finetunning_weights_tapnext(model_name, epoch, layers='vishead_only')

        #epoch = 'BEST'
        #ckpt_path = get_finetunning_weights_tapnext_best(model_name)

        type_tumor_idx, video_idx = i, 1

        probe_frames_folder = get_raw_frames_path(type_tumor_idx, video_idx)

        output_video_path = get_predictions_video_path(model_name, type_tumor_idx, video_idx, epoch)

        output_dir = os.path.dirname(output_video_path)
        os.makedirs(output_dir, exist_ok=True)

        MODEL_RES = (256, 256)
        OUTPUT_RES = (2048, 1536)
        NUMBER_TOTAL_FRAMES = 1000
        POINT_MARKING_RANGE = 40
        window_size = 1024
        step = window_size - 20
        FRAME_DELAY = 70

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

            print("A carregar frames para memória (apenas baixa resolução para o modelo)...")
            for f in tqdm.tqdm(frame_files):
                img_path = os.path.join(folder_path, f)

                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                img_model = cv2.resize(img, model_res, interpolation=cv2.INTER_LINEAR)
                img_np = np.array(img_model, dtype=np.float32)
                img_np = (img_np / 127.5) - 1.0
                frames_np.append(img_np)

            video_tensor = torch.tensor(np.array(frames_np)).unsqueeze(0)

            # Retornamos os nomes dos ficheiros em vez das matrizes originais
            return video_tensor, frame_files


        def generate_first_single_query_point(y, x):
            point = [[0.0, float(y), float(x)]]
            query_point = torch.tensor(point, dtype=torch.float32).unsqueeze(0)
            return query_point


        def generate_multi_query_points(coords_list):
            """Gera um tensor batchado com vários pontos para poupar passagens no modelo"""
            points = [[0.0, float(y), float(x)] for y, x in coords_list]
            return torch.tensor(points, dtype=torch.float32).unsqueeze(0)


        def create_video(folder_path, frame_files, tracks, occluded, trail_tracks, trail_occluded, trail_starts,
                         trail_statics,
                         eval_tracks, eval_occluded, output_path, fps=24, model_res=MODEL_RES, output_res=OUTPUT_RES):
            w, h = output_res
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

            num_points = tracks.shape[0]
            np.random.seed(42)

            scale_x = output_res[0] / model_res[0]
            scale_y = output_res[1] / model_res[1]

            print(f"Rendering video")
            for i in tqdm.tqdm(range(len(frame_files))):
                # Lemos a imagem original apenas quando precisamos dela, poupando 18GB de RAM
                img_path = os.path.join(folder_path, frame_files[i])
                frame = cv2.imread(img_path)
                frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

                cv2.putText(frame, f'frame: {INITIAL_FRAME + i}', (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

                probe_path_points = []
                for f_idx in range(i + 1):
                    if not occluded[0, f_idx]:
                        px = int(tracks[0, f_idx, 0] * scale_x)
                        py = int(tracks[0, f_idx, 1] * scale_y)
                        probe_path_points.append([px, py])

                if len(probe_path_points) > 1:
                    pts_probe = np.array(probe_path_points, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts_probe], isClosed=False, color=(0, 165, 255), thickness=2)

                for p in range(num_points):
                    radius = 5
                    color = (0, 255, 0)
                    if not occluded[p, i]:
                        x = int(tracks[p, i, 0] * scale_x)
                        y = int(tracks[p, i, 1] * scale_y)
                        cv2.circle(frame, (x, y), radius, color, -1)

                # --- NOVIDADE 2: Guardar as posições atuais dos pontos que foram "largados" (trail) ---
                active_trail_points = []

                for t_idx in range(len(trail_starts)):
                    drop_f, safe_f, static_x, static_y = trail_statics[t_idx]

                    if drop_f <= i < safe_f:
                        tx = int(static_x * scale_x)
                        ty = int(static_y * scale_y)
                        cv2.circle(frame, (tx, ty), radius, (255, 255, 255), -1)
                        cv2.circle(frame, (tx, ty), radius, (0, 255, 0), 1)
                        active_trail_points.append([tx, ty])  # Guarda para interligar

                    elif i >= safe_f:
                        rel_i = i - safe_f
                        if not trail_occluded[t_idx][0, rel_i]:
                            tx = int(trail_tracks[t_idx][0, rel_i, 0] * scale_x)
                            ty = int(trail_tracks[t_idx][0, rel_i, 1] * scale_y)
                            cv2.circle(frame, (tx, ty), radius, (255, 255, 255), -1)
                            cv2.circle(frame, (tx, ty), radius, (0, 255, 0), 1)
                            active_trail_points.append([tx, ty])  # Guarda para interligar

                if len(active_trail_points) > 1:
                    pts_tissue = np.array(active_trail_points, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts_tissue], isClosed=False, color=(255, 0, 255), thickness=2)

                # Desenhar os pontos de avaliação
                for e_idx in range(len(eval_tracks)):
                    if not eval_occluded[e_idx][0, i]:
                        ex = int(eval_tracks[e_idx][0, i, 0] * scale_x)
                        ey = int(eval_tracks[e_idx][0, i, 1] * scale_y)
                        cv2.circle(frame, (ex, ey), radius, (0, 0, 255), -1)  # Vermelho em BGR
                        cv2.circle(frame, (ex, ey), radius, (255, 255, 255), 1)  # Contorno branco

                # --- LINHA QUE INTERLIGA OS PONTOS (PROBE + AVALIAÇÃO) ---
                pontos_interligados = []

                # 1. Obter a posição atual do probe (se não estiver ocluído)
                if not occluded[0, i]:
                    px = int(tracks[0, i, 0] * scale_x)
                    py = int(tracks[0, i, 1] * scale_y)
                    pontos_interligados.append([px, py])

                # 2. Obter a posição atual dos pontos de avaliação
                for e_idx in range(len(eval_tracks)):
                    if not eval_occluded[e_idx][0, i]:
                        ex = int(eval_tracks[e_idx][0, i, 0] * scale_x)
                        ey = int(eval_tracks[e_idx][0, i, 1] * scale_y)
                        pontos_interligados.append([ex, ey])

                # 3. Desenhar a linha que os une
                if len(pontos_interligados) > 1:
                    pts_rede = np.array(pontos_interligados, np.int32).reshape((-1, 1, 2))

                    # isClosed=True fecha o desenho (liga o último ponto de volta ao probe)
                    # color=(0, 255, 255) é amarelo em BGR
                    cv2.polylines(frame, [pts_rede], isClosed=True, color=(0, 255, 255), thickness=2)

                out.write(frame)

            out.release()
            print(f"Guardado em: {output_path}")


        def run_tracking_only(model, video_tensor, query_points, chunk_size=32):
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                    total_frames = video_tensor.shape[1]

                    # 1. Processa o primeiro bloco (inicializa as queries)
                    first_chunk_size = min(chunk_size, total_frames)
                    pred_tracks, track_logits, visible_logits, tracking_state = model(
                        video=video_tensor[:, :first_chunk_size], query_points=query_points
                    )

                    pred_visible = visible_logits > 0
                    out_tracks = [pred_tracks.cpu()]
                    out_visible = [pred_visible.cpu()]

                    for start_frame in tqdm.tqdm(range(first_chunk_size, total_frames, chunk_size),
                                                 desc="Tracking blocks",
                                                 leave=False):
                        end_frame = min(start_frame + chunk_size, total_frames)

                        (
                            curr_tracks,
                            curr_track_logits,
                            curr_visible_logits,
                            tracking_state,
                        ) = model(
                            video=video_tensor[:, start_frame:end_frame],
                            state=tracking_state,
                        )
                        curr_visible = curr_visible_logits > 0

                        out_tracks.append(curr_tracks.cpu())
                        out_visible.append(curr_visible.cpu())

                    # Junta todos os blocos processados no formato original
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

            # state_dict_to_load = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            # model.load_state_dict({k.replace('tapnext.', ''): v for k, v in state_dict_to_load.items()})

            model.load_state_dict(clean_state_dict, strict=True)
            print("Pesos carregados com sucesso!")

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

            current_video_key = f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'
            current_video_info = video_information.get(current_video_key, {})

            for pt_idx in range(1, 6):
                pt_key = f'point_{pt_idx}'
                if pt_key in current_video_info:
                    raw_y = current_video_info[pt_key]['y']
                    raw_x = current_video_info[pt_key]['x']
                    points_to_track.append((raw_y * scale_y_model, raw_x * scale_x_model))

            num_queries = len(points_to_track)

            list_tracks = []
            list_occluded = []

            print(f"\nTracking {num_queries} pontos (Probe + Eval): window {window_size}, step {step}...")

            for start_idx in range(0, total_frames - 1, step):
                end_idx = start_idx + window_size

                if end_idx > total_frames:
                    end_idx = total_frames

                if end_idx - start_idx < 2:
                    break

                print(f"processing from: {start_idx} until {end_idx}")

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

            eval_tracks_list = [final_all_tracks[i:i + 1] for i in range(1, num_queries)]
            eval_occl_list = [final_all_occluded[i:i + 1] for i in range(1, num_queries)]

            print(f"Tracking done.")

            trail_tracks_list = []
            trail_occl_list = []
            trail_start_frames = []
            trail_static_frames = []

            for drop_frame in range(0, total_frames, POINT_MARKING_RANGE):
                if final_occluded[0, drop_frame]:
                    continue

                qx = final_tracks[0, drop_frame, 0]
                qy = final_tracks[0, drop_frame, 1]

                safe_frame = drop_frame + FRAME_DELAY

                if safe_frame >= total_frames:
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
                    'visibility': 1 if is_occluded else 2,
                })

            df_preds = pd.DataFrame(results)

            df_preds.to_csv(csv_output_path, index=False)
            print(f"Predictions saved on: {csv_output_path}")

            create_video(probe_frames_folder, frame_files, final_tracks, final_occluded,
                         trail_tracks_list, trail_occl_list, trail_start_frames, trail_static_frames,
                         eval_tracks_list, eval_occl_list,
                         output_video_path, model_res=MODEL_RES, output_res=OUTPUT_RES)