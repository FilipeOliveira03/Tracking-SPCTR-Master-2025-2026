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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

type_tumor_list = get_type_tumor_list()

number_video_list = get_number_video_list()

video_information = {
    f'{type_tumor_list[0]}_{number_video_list[1]}' : { #large_round_specimen
        'initial_frame' : 120,
        'initial_point_y' : 700,
        'initial_point_x' : 2034,
    },
    f'{type_tumor_list[0]}_{number_video_list[2]}' : { #large_round_specimen
        'initial_frame' : 67,
        'initial_point_y' : 676,
        'initial_point_x' : 2047,
    },
    f'{type_tumor_list[1]}_{number_video_list[1]}' : { #small_specimen
            'initial_frame' : 73,
            'initial_point_y' : 50,
            'initial_point_x' : 1435,
    },
    f'{type_tumor_list[1]}_{number_video_list[2]}' : { #small_specimen
            'initial_frame' : 9,
            'initial_point_y' : 160,
            'initial_point_x' : 1996,
    },
}

#model_name = 'tapnextpp'
model_name = 'tapnextpp_fine_tunned'

type_tumor_idx, video_idx = 1, 2

probe_frames_folder = get_raw_frames_path(type_tumor_idx, video_idx)
#ckpt_path = get_weights_tapnextpp()
ckpt_path = get_finetunning_weights_tapnextpp(50)
output_video_path = get_predictions_video_path(model_name, type_tumor_idx, video_idx)

output_dir = os.path.dirname(output_video_path)
os.makedirs(output_dir, exist_ok=True)

MODEL_RES = (256, 256)
OUTPUT_RES = (2048, 1536)
NUMBER_TOTAL_FRAMES = 1000
POINT_MARKING_RANGE = 20
window_size = 1024
step = window_size - 20

INITIAL_FRAME = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}']['initial_frame']
initial_point_y = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}']['initial_point_y']
initial_point_x = video_information[f'{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}']['initial_point_x']


def load_frames(folder_path, model_res, output_res, start_frame = 0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])

    frame_files = frame_files[start_frame:start_frame+NUMBER_TOTAL_FRAMES]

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

    print(f"Generating {POINT_MARKING_RANGE} frames...")
    for i in tqdm.tqdm(range(len(frames))):
        frame = frames[i].copy()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.putText(frame, f'frame: {INITIAL_FRAME + i}', (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        for p in range(num_points):
            radius = 5
            color = (0, 255, 0)

            # fixed marks
            # for m in range(POINT_MARKING_RANGE, i + 1, POINT_MARKING_RANGE):
            #     if not occluded[p, m]:
            #         mx = int(tracks[p, m, 0] * scale_x)
            #         my = int(tracks[p, m, 1] * scale_y)
            #         # Marca branca com contorno da cor do ponto
            #         cv2.circle(frame, (mx, my), radius, (255, 255, 255), -1)
            #         cv2.circle(frame, (mx, my), radius, color, 1)

            #if not occluded[p, i]:
            x = int(tracks[p, i, 0] * scale_x)
            y = int(tracks[p, i, 1] * scale_y)
            cv2.circle(frame, (x, y), radius, color, -1)

        out.write(frame)

    out.release()
    print(f"Saved on: {output_path}")


def run_tracking_only(model, video_tensor, query_points):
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

                out_tracks.append(curr_tracks.cpu())
                out_visible.append(curr_visible.cpu())

            tracks = torch.cat(out_tracks, dim=1).transpose(1, 2)
            visible = torch.cat(out_visible, dim=1).transpose(1, 2)
            occluded = ~(visible.squeeze(-1))

            return tracks.numpy()[0, ..., ::-1], occluded.numpy()[0]


if __name__ == "__main__":
    print("Initializing model")
    model = TAPNext(image_size=MODEL_RES)

    print("LoRa")
    inject_lora(model, r=8)

    ckpt = torch.load(ckpt_path, map_location='cpu')

    if 'state_dict' in ckpt:
        state_dict_raw = ckpt['state_dict']
    else:
        state_dict_raw = ckpt

    state_dict_clean = {k.replace('tapnext.', ''): v for k, v in state_dict_raw.items()}

    model.load_state_dict(state_dict_clean)

    model.cuda()
    model.to(device)


    print("Loading Frames")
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
        # O modelo devolve [x, y] por causa do [..., ::-1] no run_tracking_only
        pred_x_scaled = final_tracks[0, i, 0] * scale_x
        pred_y_scaled = final_tracks[0, i, 1] * scale_y

        is_occluded = final_occluded[0, i]

        results.append({
            'point_id': 0,
            'frame': INITIAL_FRAME + i,
            'x': int(pred_x_scaled),
            'y': int(pred_y_scaled),
            'visibility': 1,#'visibility': 2 if is_occluded else 1,
        })

    df_preds = pd.DataFrame(results)
    df_preds.to_csv(csv_output_path, index=False)
    print(f"Predictions saved on: {csv_output_path}")
    # ---------------------------------------

    create_video(orig_frames, final_tracks, final_occluded, output_video_path,
                 model_res=MODEL_RES, output_res=OUTPUT_RES)

