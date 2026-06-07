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


def load_frames(folder_path, model_res, num_frames, start_frame=0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])

    available_frames = len(frame_files) - start_frame
    actual_num_frames = min(num_frames, available_frames)

    frame_files = frame_files[start_frame:start_frame + actual_num_frames]
    frames_np = []

    print(f"Loading {actual_num_frames} frames into memory...")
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
    return torch.tensor(point, dtype=torch.float32).unsqueeze(0)


def generate_multi_query_points(coords_list):
    points = [[0.0, float(y), float(x)] for y, x in coords_list]
    return torch.tensor(points, dtype=torch.float32).unsqueeze(0)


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

            for start_frame in range(first_chunk_size, total_frames, chunk_size):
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


def run_sliding_window_tracking(model, video_tensor, initial_points, window_size, step, total_frames):
    points_to_track = list(initial_points)
    num_queries = len(points_to_track)
    list_tracks = []
    list_occluded = []

    for start_idx in tqdm.tqdm(range(0, total_frames - 1, step), desc="Sliding Window", leave=False):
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
    return final_all_tracks, final_all_occluded


def generate_and_track_trails(model, video_tensor, final_tracks, final_occluded, scale_x_out, scale_y_out):
    total_frames = video_tensor.shape[1]
    dropped_points = []

    DROP_DISTANCE = 40.0
    THAW_DISTANCE = 40.0
    MAX_DROP_DISTANCE = 70.0

    tracks_0 = final_tracks[0]
    occl_0 = final_occluded[0]

    if not occl_0[0]:
        first_x = tracks_0[0, 0]
        first_y = tracks_0[0, 1]
        dropped_points.append({'drop_frame': 0, 'x': first_x, 'y': first_y, 'thaw_frame': None})
        last_drop_x_scaled = first_x * scale_x_out
        last_drop_y_scaled = first_y * scale_y_out
    else:
        last_drop_x_scaled, last_drop_y_scaled = None, None

    for i in range(1, total_frames):
        if occl_0[i]:
            continue

        curr_x = tracks_0[i, 0]
        curr_y = tracks_0[i, 1]
        curr_x_scaled = curr_x * scale_x_out
        curr_y_scaled = curr_y * scale_y_out

        if last_drop_x_scaled is not None:
            dist_to_last_drop = np.sqrt(
                (curr_x_scaled - last_drop_x_scaled) ** 2 + (curr_y_scaled - last_drop_y_scaled) ** 2)
            if dist_to_last_drop >= DROP_DISTANCE:
                if dist_to_last_drop <= MAX_DROP_DISTANCE:
                    dropped_points.append({'drop_frame': i, 'x': curr_x, 'y': curr_y, 'thaw_frame': None})
                    last_drop_x_scaled = curr_x_scaled
                    last_drop_y_scaled = curr_y_scaled
                else:
                    last_drop_x_scaled = curr_x_scaled
                    last_drop_y_scaled = curr_y_scaled
        else:
            dropped_points.append({'drop_frame': i, 'x': curr_x, 'y': curr_y, 'thaw_frame': None})
            last_drop_x_scaled = curr_x_scaled
            last_drop_y_scaled = curr_y_scaled

        for dp in dropped_points:
            if dp['thaw_frame'] is None and dp['drop_frame'] < i:
                dist_to_frozen = np.sqrt(
                    (curr_x_scaled - (dp['x'] * scale_x_out)) ** 2 + (curr_y_scaled - (dp['y'] * scale_y_out)) ** 2)
                if dist_to_frozen >= THAW_DISTANCE:
                    dp['thaw_frame'] = i

    trail_tracks_list = []
    trail_occl_list = []
    trail_start_frames = []
    trail_static_frames = []

    print(f" -> Static points generated: {len(dropped_points)}")
    for dp in tqdm.tqdm(dropped_points, desc="Tracking Trail Points", leave=False):
        drop_frame = dp['drop_frame']
        qx, qy = dp['x'], dp['y']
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

    return trail_tracks_list, trail_occl_list, trail_start_frames, trail_static_frames


def load_tapnext_model(ckpt_path):
    model = TAPNext(image_size=(256, 256))
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    clean_state_dict = {k.replace('tapnext.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict, strict=True)
    model.cuda()
    model.eval()
    return model


def load_ground_truth(csv_path, initial_frame, num_frames):
    df = pd.read_csv(csv_path)

    gt_tracks = np.zeros((num_frames, 2))
    gt_occ = np.ones((num_frames,), dtype=bool)

    for i in range(num_frames):
        current_frame = initial_frame + i
        frame_name = f"image_{current_frame:05d}.jpg"
        row = df[df['frame'] == frame_name]

        if not row.empty:
            is_detected = row.iloc[0]['detected']
            if str(is_detected).strip().lower() == 'true':
                gt_tracks[i, 0] = row.iloc[0]['tip_x']
                gt_tracks[i, 1] = row.iloc[0]['tip_y']
                gt_occ[i] = False

    return gt_tracks, gt_occ


def draw_trails(frame, i, trail_starts, trail_statics, trail_tracks, trail_occluded, scale_x, scale_y, color_dot,
                color_line, main_point):
    active_trail_points = []
    radius = 3

    for t_idx in range(len(trail_starts)):
        drop_f, safe_f, static_x, static_y = trail_statics[t_idx]

        if drop_f <= i < safe_f:
            tx = int(static_x * scale_x)
            ty = int(static_y * scale_y)
            cv2.circle(frame, (tx, ty), radius, color_dot, -1)
            active_trail_points.append((tx, ty))

        elif i >= safe_f:
            rel_i = i - safe_f
            if trail_occluded[t_idx] is not None and rel_i < trail_occluded[t_idx].shape[1] and not \
                    trail_occluded[t_idx][0, rel_i]:
                tx = int(trail_tracks[t_idx][0, rel_i, 0] * scale_x)
                ty = int(trail_tracks[t_idx][0, rel_i, 1] * scale_y)
                cv2.circle(frame, (tx, ty), radius, color_dot, -1)
                active_trail_points.append((tx, ty))

    if main_point is not None:
        active_trail_points.append(main_point)

    for k in range(1, len(active_trail_points)):
        prev_pt = active_trail_points[k - 1]
        curr_pt = active_trail_points[k]
        cv2.line(frame, prev_pt, curr_pt, color_line, 2)


def render_comparison_video(
        folder_path, frame_files, initial_frame, output_path, output_res,
        tracks_A, occ_A, style_A, label_A,
        tracks_B, occ_B, style_B, label_B,
        t_starts_A=None, t_statics_A=None, t_tracks_A=None, t_occl_A=None,
        t_starts_B=None, t_statics_B=None, t_tracks_B=None, t_occl_B=None,
        scale_x=1.0, scale_y=1.0, is_gt_comparison=False
):
    w, h = output_res
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 24, (w, h))

    num_points = tracks_A.shape[0]

    for i in tqdm.tqdm(range(len(frame_files)), desc=f"Rendering {label_A} vs {label_B}", leave=False):
        img_path = os.path.join(folder_path, frame_files[i])
        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

        main_pt_A, main_pt_B = None, None

        for p in range(num_points):
            x_A, y_A = None, None
            if not occ_A[p, i]:
                x_A, y_A = int(tracks_A[p, i, 0] * scale_x), int(tracks_A[p, i, 1] * scale_y)
                cv2.drawMarker(frame, (x_A, y_A), style_A['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12,
                               thickness=3)
                if p == 0: main_pt_A = (x_A, y_A)

            x_B, y_B = None, None
            if is_gt_comparison and p > 0:
                pass
            elif not occ_B[p, i]:
                idx_B = 0 if tracks_B.shape[0] == 1 else p
                scale_x_B = 1.0 if is_gt_comparison else scale_x
                scale_y_B = 1.0 if is_gt_comparison else scale_y

                x_B, y_B = int(tracks_B[idx_B, i, 0] * scale_x_B), int(tracks_B[idx_B, i, 1] * scale_y_B)

                if is_gt_comparison:
                    cv2.drawMarker(frame, (x_B, y_B), style_B['head'], markerType=cv2.MARKER_CROSS, markerSize=14,
                                   thickness=2)
                else:
                    cv2.drawMarker(frame, (x_B, y_B), style_B['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12,
                                   thickness=3)

                if p == 0: main_pt_B = (x_B, y_B)

            if x_A is not None and x_B is not None:
                cv2.line(frame, (x_A, y_A), (x_B, y_B), (0, 255, 255), 2)

        if t_starts_A is not None:
            draw_trails(frame, i, t_starts_A, t_statics_A, t_tracks_A, t_occl_A, scale_x, scale_y, style_A['dot'],
                        style_A['line'], main_pt_A)

        if t_starts_B is not None:
            draw_trails(frame, i, t_starts_B, t_statics_B, t_tracks_B, t_occl_B, scale_x, scale_y, style_B['dot'],
                        style_B['line'], main_pt_B)

        out.write(frame)
    out.release()


def render_triple_comparison_tip_only(
        folder_path, frame_files, initial_frame, output_path, output_res,
        tracks_base, occ_base, style_base, label_base,
        tracks_ft, occ_ft, style_ft, label_ft,
        tracks_gt, occ_gt, style_gt, label_gt,
        scale_x=1.0, scale_y=1.0
):
    w, h = output_res
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 24, (w, h))

    for i in tqdm.tqdm(range(len(frame_files)), desc="Rendering Triple Tip Comparison", leave=False):
        img_path = os.path.join(folder_path, frame_files[i])
        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

        x_b, y_b = None, None
        if not occ_base[0, i]:
            x_b, y_b = int(tracks_base[0, i, 0] * scale_x), int(tracks_base[0, i, 1] * scale_y)
            cv2.drawMarker(frame, (x_b, y_b), style_base['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12,
                           thickness=3)

        x_f, y_f = None, None
        if not occ_ft[0, i]:
            x_f, y_f = int(tracks_ft[0, i, 0] * scale_x), int(tracks_ft[0, i, 1] * scale_y)
            cv2.drawMarker(frame, (x_f, y_f), style_ft['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12,
                           thickness=3)

        x_g, y_g = None, None
        if not occ_gt[0, i]:
            x_g, y_g = int(tracks_gt[0, i, 0]), int(tracks_gt[0, i, 1])
            cv2.drawMarker(frame, (x_g, y_g), style_gt['head'], markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

        if x_g is not None and y_g is not None:
            if x_b is not None and y_b is not None:
                cv2.line(frame, (x_g, y_g), (x_b, y_b), (0, 255, 255), 2)
            if x_f is not None and y_f is not None:
                cv2.line(frame, (x_g, y_g), (x_f, y_f), (0, 255, 255), 2)

        out.write(frame)
    out.release()


def render_trajectory_comparison(
        folder_path, frame_files, initial_frame, output_path, output_res,
        tracks_base, occ_base, style_base, label_base,
        tracks_ft, occ_ft, style_ft, label_ft,
        tracks_gt, occ_gt, style_gt, label_gt,
        t_starts_b, t_statics_b, t_tracks_b, t_occl_b,
        t_starts_ft, t_statics_ft, t_tracks_ft, t_occl_ft,
        scale_x=1.0, scale_y=1.0
):
    w, h = output_res
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 24, (w, h))

    snapshot_dir = os.path.join(os.path.dirname(output_path), "snapshots_trajetoria")
    os.makedirs(snapshot_dir, exist_ok=True)

    for i in tqdm.tqdm(range(len(frame_files)), desc="Rendering Trajectory Comparison", leave=False):
        img_path = os.path.join(folder_path, frame_files[i])
        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, output_res, interpolation=cv2.INTER_LINEAR)

        # Baseline
        pt_base = None
        if not occ_base[0, i]:
            pt_base = (int(tracks_base[0, i, 0] * scale_x), int(tracks_base[0, i, 1] * scale_y))
            cv2.drawMarker(frame, pt_base, style_base['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12,
                           thickness=3)

        if t_starts_b is not None:
            draw_trails(frame, i, t_starts_b, t_statics_b, t_tracks_b, t_occl_b, scale_x, scale_y, style_base['dot'],
                        style_base['line'], pt_base)

        # Fine-Tuned
        pt_ft = None
        if not occ_ft[0, i]:
            pt_ft = (int(tracks_ft[0, i, 0] * scale_x), int(tracks_ft[0, i, 1] * scale_y))
            cv2.drawMarker(frame, pt_ft, style_ft['head'], markerType=cv2.MARKER_DIAMOND, markerSize=12, thickness=3)

        if t_starts_ft is not None:
            draw_trails(frame, i, t_starts_ft, t_statics_ft, t_tracks_ft, t_occl_ft, scale_x, scale_y, style_ft['dot'],
                        style_ft['line'], pt_ft)

        # Ground Truth
        if tracks_gt is not None:
            last_valid_gt = None
            for prev_i in range(i, -1, -1):
                if not occ_gt[0, prev_i]:
                    last_valid_gt = (int(tracks_gt[0, prev_i, 0]), int(tracks_gt[0, prev_i, 1]))
                    break

            if last_valid_gt is not None:
                cv2.drawMarker(frame, last_valid_gt, style_gt['head'], markerType=cv2.MARKER_CROSS, markerSize=14,
                               thickness=2)

        out.write(frame)

        if (i + 1) % 20 == 0:
            snapshot_path = os.path.join(snapshot_dir, f"trajectory_snap_frame_{initial_frame + i}.jpg")
            cv2.imwrite(snapshot_path, frame)

    out.release()


if __name__ == "__main__":

    print(f"\n--- Processing Pork Belly Tracking ---")

    ckpt_path_baseline = get_weights_tapnextpp()
    ckpt_path_ft = '/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/tapnextpp_3lay_vishead_48frames_lightrollaug/tapnextpp_3_layers_25epochs_ckpt.pth'

    probe_frames_folder = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames'
    base_output_path = get_videocomparison_baseline_finetunned_outputh_path('pork_belly')

    if not base_output_path.endswith('.mp4'):
        base_output_path += '.mp4'

    output_dir = os.path.dirname(base_output_path)
    os.makedirs(output_dir, exist_ok=True)

    MODEL_RES = (256, 256)
    OUTPUT_RES = (2048, 1536)
    NUMBER_TOTAL_FRAMES = 300
    window_size = 1024
    step = window_size - 20

    INITIAL_FRAME = 2075
    INITIAL_POINT_Y = 944.45
    INITIAL_POINT_X = 732.73

    video_tensor, frame_files = load_frames(probe_frames_folder, MODEL_RES, NUMBER_TOTAL_FRAMES, INITIAL_FRAME)
    video_tensor = video_tensor.cuda()
    total_frames = video_tensor.shape[1]

    first_img_path = os.path.join(probe_frames_folder, frame_files[0])
    with Image.open(first_img_path) as img:
        orig_w, orig_h = img.size

    scale_y_model = MODEL_RES[0] / orig_h
    scale_x_model = MODEL_RES[1] / orig_w

    raw_points_to_track = [(INITIAL_POINT_Y, INITIAL_POINT_X)]
    scaled_points = [(y * scale_y_model, x * scale_x_model) for y, x in raw_points_to_track]

    scale_x_out = OUTPUT_RES[0] / MODEL_RES[0]
    scale_y_out = OUTPUT_RES[1] / MODEL_RES[1]

    print("\n>> [1/2] Running full pipeline for BASELINE...")
    model_base = load_tapnext_model(ckpt_path_baseline)
    tracks_b, occ_b = run_sliding_window_tracking(model_base, video_tensor, scaled_points, window_size, step,
                                                  total_frames)
    t_tracks_b, t_occl_b, t_starts_b, t_statics_b = generate_and_track_trails(model_base, video_tensor, tracks_b, occ_b,
                                                                              scale_x_out, scale_y_out)

    del model_base
    torch.cuda.empty_cache()

    print("\n>> [2/2] Running full pipeline for FINE-TUNED...")
    model_ft = load_tapnext_model(ckpt_path_ft)
    tracks_ft, occ_ft = run_sliding_window_tracking(model_ft, video_tensor, scaled_points, window_size, step,
                                                    total_frames)
    t_tracks_ft, t_occl_ft, t_starts_ft, t_statics_ft = generate_and_track_trails(model_ft, video_tensor, tracks_ft,
                                                                                  occ_ft, scale_x_out, scale_y_out)

    del model_ft
    torch.cuda.empty_cache()

    gt_csv_path = '/home/student/pythonproject_sem2/project_fixpoint/data/video/pork_belly/frames_results.csv'

    if os.path.exists(gt_csv_path):
        gt_tracks, gt_occ = load_ground_truth(gt_csv_path, INITIAL_FRAME, total_frames)
        gt_tracks = np.expand_dims(gt_tracks, axis=0)
        gt_occ = np.expand_dims(gt_occ, axis=0)
        has_gt = True
    else:
        print(f"\nWARNING: Ground Truth not found at {gt_csv_path}. Skipping GT videos.")
        has_gt = False
        gt_tracks, gt_occ = None, None

    # -------------------------------------------------------------
    # DICIONÁRIOS DE ESTILO (Ponta Amarela + Rastos Escuro/Florescente)
    # -------------------------------------------------------------
    COLOR_YELLOW = (0, 255, 255)  # Amarelo Brilhante (Ponta do Probe)
    COLOR_DARK_BLUE = (150, 0, 0)  # Azul Escuro Sólido (Rasto Baseline)
    COLOR_FLUORESCENT_GREEN = (0, 255, 64)  # Verde Florescente/Neon (Rasto Fine-Tuned)

    # BASELINE: Ponta Amarela (Losango) e rasto Azul Escuro
    STYLE_BASE = {
        'head': COLOR_DARK_BLUE,
        'dot': COLOR_DARK_BLUE,
        'line': COLOR_DARK_BLUE
    }

    # FINE-TUNED: Ponta Amarela (Losango) e rasto Verde Florescente
    STYLE_FT = {
        'head': COLOR_FLUORESCENT_GREEN,
        'dot': COLOR_FLUORESCENT_GREEN,
        'line': COLOR_FLUORESCENT_GREEN
    }

    # GROUND TRUTH: Mantemos em Branco Puro (Cruz) para diferenciar dos modelos
    STYLE_GT = {
        'head': (255, 255, 255),
        'dot': (255, 255, 255),
        'line': (255, 255, 255)
    }

    if has_gt:
        v1_path = base_output_path.replace('.mp4', '_Baseline_vs_GT.mp4')
        render_comparison_video(
            probe_frames_folder, frame_files, INITIAL_FRAME, v1_path, OUTPUT_RES,
            tracks_b, occ_b, STYLE_BASE, "Baseline",
            gt_tracks, gt_occ, STYLE_GT, "Ground Truth",
            t_starts_A=t_starts_b, t_statics_A=t_statics_b, t_tracks_A=t_tracks_b, t_occl_A=t_occl_b,
            scale_x=scale_x_out, scale_y=scale_y_out, is_gt_comparison=True
        )

        v2_path = base_output_path.replace('.mp4', '_FineTuned_vs_GT.mp4')
        render_comparison_video(
            probe_frames_folder, frame_files, INITIAL_FRAME, v2_path, OUTPUT_RES,
            tracks_ft, occ_ft, STYLE_FT, "Fine-Tuned",
            gt_tracks, gt_occ, STYLE_GT, "Ground Truth",
            t_starts_A=t_starts_ft, t_statics_A=t_statics_ft, t_tracks_A=t_tracks_ft, t_occl_A=t_occl_ft,
            scale_x=scale_x_out, scale_y=scale_y_out, is_gt_comparison=True
        )

    v3_path = base_output_path.replace('.mp4', '_Baseline_vs_FineTuned.mp4')
    render_comparison_video(
        probe_frames_folder, frame_files, INITIAL_FRAME, v3_path, OUTPUT_RES,
        tracks_b, occ_b, STYLE_BASE, "Baseline",
        tracks_ft, occ_ft, STYLE_FT, "Fine-Tuned",
        t_starts_A=t_starts_b, t_statics_A=t_statics_b, t_tracks_A=t_tracks_b, t_occl_A=t_occl_b,
        t_starts_B=t_starts_ft, t_statics_B=t_statics_ft, t_tracks_B=t_tracks_ft, t_occl_B=t_occl_ft,
        scale_x=scale_x_out, scale_y=scale_y_out, is_gt_comparison=False
    )

    if has_gt:
        v4_path = base_output_path.replace('.mp4', '_Triple_Comparison_Tip_Only.mp4')
        render_triple_comparison_tip_only(
            probe_frames_folder, frame_files, INITIAL_FRAME, v4_path, OUTPUT_RES,
            tracks_b, occ_b, STYLE_BASE, "Baseline",
            tracks_ft, occ_ft, STYLE_FT, "Fine-Tuned",
            gt_tracks, gt_occ, STYLE_GT, "Ground Truth",
            scale_x=scale_x_out, scale_y=scale_y_out
        )

    v5_path = base_output_path.replace('.mp4', '_Trajectory_Comparison.mp4')
    render_trajectory_comparison(
        folder_path=probe_frames_folder, frame_files=frame_files, initial_frame=INITIAL_FRAME,
        output_path=v5_path, output_res=OUTPUT_RES,
        tracks_base=tracks_b, occ_base=occ_b, style_base=STYLE_BASE, label_base="Baseline",
        tracks_ft=tracks_ft, occ_ft=occ_ft, style_ft=STYLE_FT, label_ft="Fine-Tuned",
        tracks_gt=gt_tracks, occ_gt=gt_occ, style_gt=STYLE_GT, label_gt="Ground Truth",
        t_starts_b=t_starts_b, t_statics_b=t_statics_b, t_tracks_b=t_tracks_b, t_occl_b=t_occl_b,
        t_starts_ft=t_starts_ft, t_statics_ft=t_statics_ft, t_tracks_ft=t_tracks_ft, t_occl_ft=t_occl_ft,
        scale_x=scale_x_out, scale_y=scale_y_out
    )

    print(f"\nDone! All files saved in: {output_dir}")