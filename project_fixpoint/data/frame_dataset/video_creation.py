import cv2
import os
import pandas as pd

# Configurações
frames_dir = '/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/frames'
output_video = '/home/student/pythonproject_sem2/project_fixpoint/data/video/scan_session_annotated.mp4'
fps = 30  # Podes ajustar conforme a fluidez desejada

# 1. Carregar e ordenar frames e dados
frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
df_tracking = pd.read_csv('/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/data/tracking_points.csv')
df_tracking.columns = df_tracking.columns.str.strip()  # Limpeza preventiva

# 2. Definir o codec e criar o objeto VideoWriter
first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
height, width, layers = first_frame.shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

print("A gerar vídeo... Isto pode demorar alguns segundos.")

for idx, filename in enumerate(frame_files):
    img = cv2.imread(os.path.join(frames_dir, filename))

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
print(f"✅ Vídeo guardado como: {output_video}")