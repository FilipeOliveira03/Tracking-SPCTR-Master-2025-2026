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
OUTPUT_RES = (1024, 1024)
grid_size = 20
INITIAL_FRAME = 5100


def load_frames(folder_path, model_res, output_res, start_frame = 0):
    frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])

    frame_files = frame_files[start_frame:start_frame+500]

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


def generate_query_points(resolution, grid_size):
    h, w = resolution
    y_coords = np.linspace(0, h - 1, grid_size)
    x_coords = np.linspace(0, w - 1, grid_size)

    points = []
    for y in y_coords:
        for x in x_coords:
            points.append([0.0, y, x])

    query_points = torch.tensor(points, dtype=torch.float32).unsqueeze(0)
    return query_points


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
                raio = max(3, int(3 * scale_x))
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
    print("Inicializando Modelo...")
    model = TAPNext(image_size=MODEL_RES)
    model = restore_model_from_jax_checkpoint(model, ckpt_path)
    model = model.cuda()
    model.eval()

    print("Carregando Frames...")
    video_tensor, orig_frames = load_frames(probe_frames_folder, MODEL_RES, OUTPUT_RES, INITIAL_FRAME)
    video_tensor = video_tensor.cuda()

    print("Gerando Pontos...")
    query_points = generate_query_points(MODEL_RES, grid_size).cuda()

    print("Correndo Inferência...")
    tracks, occluded = run_tracking_only(model, video_tensor, query_points)

    print("Processando Vídeo...")
    create_video(orig_frames, tracks, occluded, output_video_path, model_res=MODEL_RES, output_res=OUTPUT_RES)