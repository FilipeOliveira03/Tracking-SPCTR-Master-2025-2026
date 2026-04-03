import cv2
import os
import pandas as pd

type_tumor_list = ['large_round_specimen', 'small_specimen']
number_video_list = ['0', '1', '2', '3']

type_tumor_idx = 1
video_idx = 1

probe_frames_folder = f'/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/{type_tumor_list[type_tumor_idx]}/raw_video_frames/{number_video_list[video_idx]}'
output_video_path = f'/home/student/pythonproject_sem2/project_fixpoint/data/video/annotated/{type_tumor_list[type_tumor_idx]}/tracking_{type_tumor_list[type_tumor_idx]}_{number_video_list[video_idx]}.mp4'

output_dir = os.path.dirname(output_video_path)
os.makedirs(output_dir, exist_ok=True)

df_tracking = pd.read_csv('/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_speciment/1/tracking_points.csv')
df_tracking.columns = df_tracking.columns.str.strip()

fps = 30
start_frame = df_tracking['frame'][0]

frame_files = sorted([f for f in os.listdir(probe_frames_folder) if f.endswith('.jpg')])
frame_files = frame_files[start_frame:]

first_frame = cv2.imread(os.path.join(probe_frames_folder, frame_files[0]))
height, width, layers = first_frame.shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

print("A gerar vídeo... Isto pode demorar alguns segundos.")

for idx, filename in enumerate(frame_files, start=start_frame):
    img = cv2.imread(os.path.join(probe_frames_folder, filename))

    # Extrair pontos para este frame (usando a coluna 'frame' que descobrimos)
    points = df_tracking[df_tracking['frame'] == idx]

    for _, row in points.iterrows():
        # 0: Not in frame, 1: Occluded, 2: Visible
        if row['visibility'] == 2:
            cv2.circle(img, (int(row['x']), int(row['y'])), 5, (0, 255, 0), -1)  # Verde para visível
        elif row['visibility'] == 1:
            cv2.circle(img, (int(row['x']), int(row['y'])), 5, (0, 255, 255), -1)  # Amarelo para ocluso

    video.write(img)

video.release()
print(f"Vídeo guardado como: {output_video_path}")