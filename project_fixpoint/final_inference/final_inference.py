import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import onnxruntime as ort
ort.set_default_logger_severity(4)

import json
import cv2
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from pathlib import Path

from tapnet.tapnext.tapnext_torch import TAPNext
from segmentation.elements.load_model import create_unet_pt, load_model_pt
from segmentation.elements.predict import predict_segmentation_pt, logits_to_ids
from probe_tip.probe_tracker import ProbeTracker

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config():
    config_path = PROJECT_ROOT / "config.json"
    if not config_path.exists():
        return {
            "input_dir": "/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames",
            "initial_frame": None,
            "max_frames": None,
        }
    with open(config_path, "r") as f:
        return json.load(f)


def get_model_path(folder_name, pattern):
    target = PROJECT_ROOT / folder_name
    if not target.exists():
        target = PROJECT_ROOT.parent / folder_name
    return str(next(target.rglob(pattern)))


def parse_value(val):
    if val is None or str(val).strip().lower() == "none":
        return None
    return int(val)


UNET_WEIGHTS = get_model_path("segmentation", "*.pth")
DET_ONNX = get_model_path("probe_tip", "*rfdetr*.onnx")
KP_ONNX = get_model_path("probe_tip", "*efficientnet*.onnx")
TAPNEXT_WEIGHTS = get_model_path("tapnext_model", "tapnextpp_finetuned_ckpt.pth")

MODEL_RES = (256, 256)
OUTPUT_RES = (2048, 1536)
DROP_DIST = 40.0
THAW_DIST = 40.0
BG_ID, TISSUE_ID, PROBE_ID = 0, 1, 2


def find_start_trigger(frames_dir, tracker, max_frames=None):
    files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith('.jpg', '.jpeg', '.png')])
    if max_frames is not None:
        files = files[:max_frames]

    first_idx = None

    for idx, f in enumerate(files):
        img_path = os.path.join(frames_dir, f)
        frame = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        tx, ty = tracker.predict(frame, threshold=0.85)
        if tx is not None and ty is not None:
            first_idx = idx
            break

    if first_idx is None:
        raise ValueError("Probe never detected.")

    target_idx = first_idx + 50

    for idx in range(target_idx, len(files)):
        img_path = os.path.join(frames_dir, files[idx])
        frame = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        tx, ty = tracker.predict(frame, threshold=0.85)
        if tx is not None and ty is not None:
            return idx, tx, ty

    raise ValueError("Probe lost.")


def get_tissue_mask(img_path, model, transform, device):
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    tensor = transform(cv2.resize(img, MODEL_RES)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = predict_segmentation_pt(model, tensor)
        mask = logits_to_ids(out[0])
    return np.squeeze(mask.cpu().numpy().astype(np.uint8))


def load_video_tensor(folder_path, start_frame=0, max_frames=None):
    files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])[start_frame:]
    if max_frames is not None:
        files = files[:max_frames]

    frames = []
    for f in tqdm(files, desc="Loading frames", ncols=100):
        img = cv2.cvtColor(cv2.imread(os.path.join(folder_path, f)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, MODEL_RES, interpolation=cv2.INTER_LINEAR)
        frames.append((np.array(img, dtype=np.float32) / 127.5) - 1.0)

    return torch.tensor(np.array(frames)).unsqueeze(0), files


def run_tapnext_tracking(model, video_tensor, queries, chunk_size=32, verbose=True):
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        total_frames = video_tensor.shape[1]
        first_chunk = min(chunk_size, total_frames)

        pred_tracks, _, vis_logits, state = model(video=video_tensor[:, :first_chunk], query_points=queries)
        out_tracks, out_vis = [pred_tracks.cpu()], [(vis_logits > 0).cpu()]

        loop_iter = range(first_chunk, total_frames, chunk_size)
        if verbose:
            loop_iter = tqdm(loop_iter, leave=False, desc="Tracking chunks", ncols=100)

        for start in loop_iter:
            end = min(start + chunk_size, total_frames)
            curr_tracks, _, curr_vis_logits, state = model(video=video_tensor[:, start:end], state=state)
            out_tracks.append(curr_tracks.cpu())
            out_vis.append((curr_vis_logits > 0).cpu())

        tracks = torch.cat(out_tracks, dim=1).transpose(1, 2)
        visible = torch.cat(out_vis, dim=1).transpose(1, 2)
        return tracks.numpy()[0, ..., ::-1], ~(visible.squeeze(-1)).numpy()[0]


def render_video(folder_path, files, tracks, occluded, trail_tracks, trail_occluded, trail_starts,
                 trail_statics, output_path, unet_model, unet_transform, device, fps=24):
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, OUTPUT_RES)
    scale_x, scale_y = OUTPUT_RES[0] / MODEL_RES[0], OUTPUT_RES[1] / MODEL_RES[1]

    for i in tqdm(range(len(files)), desc="Rendering video", ncols=100):
        img_path = os.path.join(folder_path, files[i])
        frame = cv2.resize(cv2.imread(img_path), OUTPUT_RES)
        mask = get_tissue_mask(img_path, unet_model, unet_transform, device)

        for t_idx, (drop_f, safe_f, sx, sy) in enumerate(trail_statics):
            if drop_f <= i < safe_f:
                px, py = np.clip([int(sx), int(sy)], 0, MODEL_RES[0] - 1)
                if mask[py, px] == TISSUE_ID:
                    tx, ty = int(sx * scale_x), int(sy * scale_y)
                    cv2.circle(frame, (tx, ty), 5, (255, 255, 255), -1)
                    cv2.circle(frame, (tx, ty), 5, (0, 255, 0), 1)

            elif i >= safe_f:
                rel_i = i - safe_f
                if trail_occluded[t_idx] is not None and not trail_occluded[t_idx][0, rel_i]:
                    tx_unscaled = trail_tracks[t_idx][0, rel_i, 0]
                    ty_unscaled = trail_tracks[t_idx][0, rel_i, 1]
                    px, py = np.clip([int(tx_unscaled), int(ty_unscaled)], 0, MODEL_RES[0] - 1)
                    if mask[py, px] == TISSUE_ID:
                        tx = int(tx_unscaled * scale_x)
                        ty = int(ty_unscaled * scale_y)
                        cv2.circle(frame, (tx, ty), 5, (255, 255, 255), -1)
                        cv2.circle(frame, (tx, ty), 5, (0, 255, 0), 1)

        if not occluded[0, i]:
            x, y = int(tracks[0, i, 0] * scale_x), int(tracks[0, i, 1] * scale_y)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        out.write(frame)
    out.release()


if __name__ == "__main__":
    config = load_config()
    input_dir = config["input_dir"]

    initial_frame = parse_value(config.get("initial_frame"))
    max_frames = parse_value(config.get("max_frames"))

    output_folder = PROJECT_ROOT / "output"
    output_folder.mkdir(exist_ok=True)
    output_file = str(output_folder / "predictions_video.mp4")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    probe_tracker = ProbeTracker(
        det_engine_path=None,
        det_onnx_path=DET_ONNX,
        kp_engine_path=None,
        kp_onnx_path=KP_ONNX,
        crop_padding=0.2,
    )
    probe_tracker.warmup()

    unet_model = create_unet_pt(num_channels=3, num_classes=3)
    load_model_pt(unet_model, UNET_WEIGHTS)
    unet_model.to(device).eval()

    unet_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    tapnext_model = TAPNext(image_size=MODEL_RES)
    ckpt = torch.load(TAPNEXT_WEIGHTS, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    tapnext_model.load_state_dict({k.replace('tapnext.', ''): v for k, v in state_dict.items()}, strict=True)
    tapnext_model.to(device).eval()

    all_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')])

    if initial_frame is not None:
        trigger_idx = initial_frame
        if trigger_idx >= len(all_files):
            raise ValueError(f"Initial frame index ({trigger_idx}) exceeds available frames ({len(all_files)}).")

        img_path = os.path.join(input_dir, all_files[trigger_idx])
        frame = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        init_x, init_y = probe_tracker.predict(frame, threshold=0.85)

        if init_x is None or init_y is None:
            raise ValueError("Probe not found in the specified initial frame.")
    else:
        trigger_idx, init_x, init_y = find_start_trigger(input_dir, probe_tracker, max_frames=max_frames)

    video_tensor, frame_files = load_video_tensor(input_dir, start_frame=trigger_idx, max_frames=max_frames)
    video_tensor = video_tensor.cuda()
    total_frames = video_tensor.shape[1]

    orig_w, orig_h = Image.open(os.path.join(input_dir, frame_files[0])).size
    scale_x_out, scale_y_out = OUTPUT_RES[0] / MODEL_RES[0], OUTPUT_RES[1] / MODEL_RES[1]

    queries = torch.tensor([[[0.0, init_y * (MODEL_RES[0] / orig_h), init_x * (MODEL_RES[1] / orig_w)]]],
                           dtype=torch.float32).cuda()

    tracks, occluded = run_tapnext_tracking(tapnext_model, video_tensor, queries, verbose=True)

    dropped_points = []
    last_drop = None

    if not occluded[0, 0]:
        dropped_points.append({
            'drop_frame': 0, 'x': tracks[0, 0, 0], 'y': tracks[0, 0, 1], 'thaw_frame': None
        })
        last_drop = (tracks[0, 0, 0] * scale_x_out, tracks[0, 0, 1] * scale_y_out)

    for i in tqdm(range(1, total_frames), desc="Placing points", ncols=100):
        if occluded[0, i]:
            continue

        cx, cy = tracks[0, i, 0], tracks[0, i, 1]
        cxs, cys = cx * scale_x_out, cy * scale_y_out

        if last_drop:
            dist = np.hypot(cxs - last_drop[0], cys - last_drop[1])
            if dist >= DROP_DIST:
                mask = get_tissue_mask(os.path.join(input_dir, frame_files[i]), unet_model, unet_transform, device)
                px, py = np.clip([int(cx), int(cy)], 0, MODEL_RES[0] - 1)

                if mask[py, px] == TISSUE_ID:
                    dropped_points.append({'drop_frame': i, 'x': cx, 'y': cy, 'thaw_frame': None})
                    last_drop = (cxs, cys)
        else:
            dropped_points.append({'drop_frame': i, 'x': cx, 'y': cy, 'thaw_frame': None})
            last_drop = (cxs, cys)

        for dp in dropped_points:
            if dp['thaw_frame'] is None and dp['drop_frame'] < i:
                dist = np.hypot(cxs - (dp['x'] * scale_x_out), cys - (dp['y'] * scale_y_out))
                if dist >= THAW_DIST:
                    dp['thaw_frame'] = i

    trail_data = {'tracks': [], 'occluded': [], 'starts': [], 'statics': []}

    for dp in tqdm(dropped_points, desc="Secondary tracking", ncols=100):
        safe_frame = dp['thaw_frame'] or total_frames
        trail_data['starts'].append(safe_frame)
        trail_data['statics'].append((dp['drop_frame'], safe_frame, dp['x'], dp['y']))

        if safe_frame >= total_frames:
            trail_data['tracks'].append(None)
            trail_data['occluded'].append(None)
            continue

        q_tensor = torch.tensor([[[0.0, dp['y'], dp['x']]]], dtype=torch.float32).cuda()
        t_tracks, t_occl = run_tapnext_tracking(tapnext_model, video_tensor[:, safe_frame:], q_tensor, verbose=False)

        trail_data['tracks'].append(t_tracks)
        trail_data['occluded'].append(t_occl)

    results = [{'point_id': 0, 'frame': i,
                'x': int(tracks[0, i, 0] * scale_x_out),
                'y': int(tracks[0, i, 1] * scale_y_out),
                'visibility': 1 if occluded[0, i] else 2}
               for i in range(tracks.shape[1])]

    pd.DataFrame(results).to_csv(output_file.replace('.mp4', '_predictions.csv'), index=False)

    render_video(input_dir, frame_files, tracks, occluded, trail_data['tracks'],
                 trail_data['occluded'], trail_data['starts'], trail_data['statics'],
                 output_file, unet_model, unet_transform, device)