import os
import sys

import cv2
import pandas as pd
import torch
import numpy as np
import tqdm
from PIL import Image
import re

from tapnet.tapnext.tapnext_torch import TAPNext
from torch import nn

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if root_path not in sys.path:
    sys.path.append(root_path)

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
    f'{type_tumor_list[1]}_{number_video_list[0]}': {  # small_specimen
        'initial_frame': 1500,
        'initial_point_y': 920,
        'initial_point_x': 1161,
    },
}

models = [
    # 'bootstapnext',
    # 'tapnextpp',
    # 'tapnextpp_adding_layer',
    # 'tapnextpp_fine_tunned_10layers_48frames',
    # 'tapnextpp_fine_tunned_10layers_32frames',
    # 'tapnextpp_headsonly_48frames',
    # 'tapnextpp_headsonly_48frames_lightrollaug',
    # 'tapnextpp_10layers_48frames_lightrollaug',
    # 'tapnextpp_2layers_48frames_lightrollaug',
    # 'tapnextpp_2layers_48frames_lightaug',
    # 'tapnextpp_2layers_48frames_rollaug',
    # 'tapnextpp_visible_head_only',
    # 'tapnextpp_2lay_vishead_48frames_lightrollaug',
    # 'tapnextpp_2lay_noheads_48frames_lightrollaug',
    # 'tapnextpp_3lay_vishead_48frames_lightrollaug',
    # 'tapnextpp_10lay_vishead_48frames_lightrollaug',
    # 'tapnextpp_4lay_vishead_48frames_lightrollaug',
    # 'tapnextpp_5lay_vishead_48frames_lightrollaug',
    'train_tapnextpp_3lay_vis_head_48frames_lightrollaug',

]

NUMBER_TOTAL_FRAMES = 250

class CoordinateFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 2)
        )

    def forward(self, coords):
        return coords + self.refine(coords)


def load_frames(folder_path, model_res, start_frame=0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])
    frame_files = frame_files[start_frame:start_frame + NUMBER_TOTAL_FRAMES]

    frames_np = []
    print("A carregar frames para memória...")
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


def generate_multi_query_points(coords_list):
    points = [[0.0, float(y), float(x)] for y, x in coords_list]
    return torch.tensor(points, dtype=torch.float32).unsqueeze(0)


def run_tracking_only(model, video_tensor, query_points, chunk_size=32, coord_filter=None):
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
            total_frames = video_tensor.shape[1]

            first_chunk_size = min(chunk_size, total_frames)
            pred_tracks, track_logits, visible_logits, tracking_state = model(
                video=video_tensor[:, :first_chunk_size], query_points=query_points
            )

            if coord_filter is not None:
                pred_tracks = coord_filter(pred_tracks)

            pred_visible = visible_logits > 0
            out_tracks = [pred_tracks.cpu()]
            out_visible = [pred_visible.cpu()]

            for start_frame in tqdm.tqdm(range(first_chunk_size, total_frames, chunk_size), desc="Tracking blocks",
                                         leave=False):
                end_frame = min(start_frame + chunk_size, total_frames)

                curr_tracks, curr_track_logits, curr_visible_logits, tracking_state = model(
                    video=video_tensor[:, start_frame:end_frame],
                    state=tracking_state,
                )

                if coord_filter is not None:
                    curr_tracks = coord_filter(curr_tracks)

                curr_visible = curr_visible_logits > 0

                out_tracks.append(curr_tracks.cpu())
                out_visible.append(curr_visible.cpu())

            tracks = torch.cat(out_tracks, dim=1).transpose(1, 2)
            visible = torch.cat(out_visible, dim=1).transpose(1, 2)
            occluded = ~(visible.squeeze(-1))

            return tracks.numpy()[0, ..., ::-1], occluded.numpy()[0]


if __name__ == "__main__":

    x = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output'

    allowed_epochs = [25, 50, 75, 100]

    for model_name in models:
        path_dos_modelos = get_finetunning_folder_weights_tapnext(model=model_name)

        if not os.path.exists(path_dos_modelos):
            print(f"Erro: O path {path_dos_modelos} não existe. A saltar o modelo {model_name}...")
            continue

        ckpt_files = [
            f for f in os.listdir(path_dos_modelos)
            if 'best' not in f.lower() and os.path.isfile(os.path.join(path_dos_modelos, f))
        ]

        for epoch_val in allowed_epochs:

            matching_files = []
            for f in ckpt_files:
                numeros_no_nome = re.findall(r'\d+', f)
                if str(epoch_val) in numeros_no_nome:
                    matching_files.append(f)

            if not matching_files:
                continue

            base_ckpt_file = None
            filter_ckpt_file = None

            if model_name == 'tapnextpp_adding_layer':
                for f in matching_files:
                    if 'filter' in f.lower():
                        filter_ckpt_file = f

                if not filter_ckpt_file:
                    print(f"Aviso: Filtro para a época [{epoch_val}] não encontrado no modelo [{model_name}].")
                    continue

                folder_name = os.path.splitext(filter_ckpt_file)[0]
                print(f"\nA processar: Modelo [{model_name}] | Época [{epoch_val}]")
                print(f" -> Checkpoint Base: [Original TAPNext++]")
                print(f" -> Checkpoint Filter: {filter_ckpt_file}")

            else:
                base_ckpt_file = matching_files[0]
                folder_name = os.path.splitext(base_ckpt_file)[0]
                print(f"\nA processar: Modelo [{model_name}] | Ficheiro [{base_ckpt_file}] | Época [{epoch_val}]")

            type_tumor_idx, video_idx = 1, 0
            probe_frames_folder = get_raw_frames_path(type_tumor_idx, video_idx)

            output_dir = os.path.join(x, model_name, 'validation', folder_name)
            os.makedirs(output_dir, exist_ok=True)
            csv_output_path = os.path.join(output_dir, 'predictions.csv')

            MODEL_RES = (256, 256)
            OUTPUT_RES = (2048, 1536)
            window_size = 1024
            step = window_size - 20

            INITIAL_FRAME = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
                'initial_frame']
            initial_point_y = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
                'initial_point_y']
            initial_point_x = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}'][
                'initial_point_x']

            print("A carregar pesos do modelo...")
            model = TAPNext(image_size=MODEL_RES)
            coord_filter = None

            if model_name == 'tapnextpp_adding_layer':
                base_ckpt_path = get_weights_tapnextpp()
                base_ckpt = torch.load(base_ckpt_path, map_location='cpu', weights_only=False)
                state_dict = base_ckpt['state_dict'] if isinstance(base_ckpt,
                                                                   dict) and 'state_dict' in base_ckpt else base_ckpt
                clean_state_dict = {k.replace('tapnext.', ''): v for k, v in state_dict.items()}
                model.load_state_dict(clean_state_dict, strict=True)

                coord_filter = CoordinateFilter()
                filter_ckpt_path = os.path.join(path_dos_modelos, filter_ckpt_file)
                filter_ckpt = torch.load(filter_ckpt_path, map_location='cpu', weights_only=False)
                coord_filter.load_state_dict(filter_ckpt, strict=True)
                coord_filter.cuda()
                coord_filter.eval()
            else:
                base_ckpt_path = os.path.join(path_dos_modelos, base_ckpt_file)
                ckpt = torch.load(base_ckpt_path, map_location='cpu', weights_only=False)
                state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
                clean_state_dict = {k.replace('tapnext.', ''): v for k, v in state_dict.items()}
                model.load_state_dict(clean_state_dict, strict=True)

            model.cuda()
            model.eval()


            video_tensor, frame_files = load_frames(probe_frames_folder, MODEL_RES, INITIAL_FRAME)
            video_tensor = video_tensor.cuda()

            first_img_path = os.path.join(probe_frames_folder, frame_files[0])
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

            for start_idx in range(0, total_frames - 1, step):
                end_idx = min(start_idx + window_size, total_frames)

                if end_idx - start_idx < 2:
                    break

                query_points = generate_multi_query_points(points_to_track).cuda()
                video_chunk = video_tensor[:, start_idx: end_idx]


                tracks_chunk, occluded_chunk = run_tracking_only(
                    model, video_chunk, query_points, coord_filter=coord_filter
                )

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
            print(f"Previsões guardadas com sucesso em: {csv_output_path}")