import os
import cv2
import torch
import numpy as np
import tqdm
from PIL import Image

# TAPNet git repo imports
from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

# Caminhos
probe_frames_folder = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/large_round_specimen/raw_video_frames/1'
ckpt_path = '/home/student/pythonproject_sem2/project_fixpoint/tapnet_repo_google/bootstapnext_ckpt.npz'
output_video_path = '/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tracking_grid_points.mp4'


MODEL_RES = (256, 256)
OUTPUT_RES = (2048, 1536)
grid_size = 20
INITIAL_FRAME = 128
NUMBER_TOTAL_FRAMES = 500
chunk_size = 70

initial_point_y = 563.96
initial_point_x = 1822.79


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
    colors = np.random.randint(0, 255, (num_points, 3), dtype=np.uint8)

    scale_x = output_res[0] / model_res[0]
    scale_y = output_res[1] / model_res[1]

    print(f"Gerando vídeo em {output_res[0]}x{output_res[1]}...")
    for i, t in enumerate(tqdm.tqdm(range(len(frames)))):
        frame = frames[t].copy()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.putText(frame, str(f'frame: {INITIAL_FRAME + i}'), (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        for p in range(num_points):
            if not occluded[p, t]:

                x = int(tracks[p, t, 0] * scale_x)
                y = int(tracks[p, t, 1] * scale_y)

                color = tuple(int(c) for c in colors[p])
                raio = 8
                cv2.circle(frame, (x, y), raio, color, -1)

        out.write(frame)

    out.release()
    print(f"Vídeo guardado: {output_path}")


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
    model = restore_model_from_jax_checkpoint(model, ckpt_path)
    model = model.cuda().eval()

    print("Loading Frames")
    video_tensor, orig_frames = load_frames(probe_frames_folder, MODEL_RES, OUTPUT_RES, INITIAL_FRAME)
    video_tensor = video_tensor.cuda()

    first_img_path = os.path.join(probe_frames_folder, os.listdir(probe_frames_folder)[0])
    with Image.open(first_img_path) as img:
        orig_w, orig_h = img.size

    scale_y_model = MODEL_RES[0] / orig_h
    scale_x_model = MODEL_RES[1] / orig_w

    window_size = 70  # Tamanho de cada bloco
    step = 60  # Onde a próxima janela começa (gera os 10 frames de overlap)
    total_frames = video_tensor.shape[1]

    list_tracks = []
    list_occluded = []

    curr_y = initial_point_y * scale_y_model
    curr_x = initial_point_x * scale_x_model

    print(f"\nIniciando Tracking: Janela {window_size}, Passo {step}...")

    for start_idx in range(0, total_frames - 1, step):
        end_idx = start_idx + window_size

        if end_idx > total_frames:
            end_idx = total_frames

        if end_idx - start_idx < 2:
            break

        print(f">> Processando: {start_idx} até {end_idx}")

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

    print(f"\nTracking concluído. Total de frames: {final_tracks.shape[1]}")

    # --- VÍDEO FINAL ---
    create_video(orig_frames, final_tracks, final_occluded, output_video_path,
                 model_res=MODEL_RES, output_res=OUTPUT_RES)
