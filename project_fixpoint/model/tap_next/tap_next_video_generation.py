import os
import cv2
import numpy as np
from natsort import natsorted
from tqdm import tqdm

# --- 1. CONFIGURAÇÃO DE CAMINHOS ---
path_video_save = '/home/student/pythonproject_sem2/project_fixpoint/model/tap_next/tap_next_videos'
path_data_inference = '/home/student/pythonproject_sem2/project_fixpoint/weights/tapnext_raw'
probe_frames_folder = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/small_specimen/raw_video_frames/0'

# O vídeo será guardado na mesma pasta onde estão os dados da inferência
output_video_name = os.path.join(path_video_save, 'tracking.mp4')

# --- 2. CARREGAR DADOS ---
print("A carregar dados de inferência...")
tracks = np.load(os.path.join(path_data_inference, 'tracks.npy'))
visibility = np.load(os.path.join(path_data_inference, 'visibility.npy'))
frame_paths = natsorted(
    [os.path.join(probe_frames_folder, f) for f in os.listdir(probe_frames_folder) if f.endswith('.jpg')])

# --- 3. CONFIGURAR O VIDEO WRITER ---
first_frame = cv2.imread(frame_paths[0])
height, width, _ = first_frame.shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec MP4 standard
video_out = cv2.VideoWriter(output_video_name, fourcc, 30.0, (width, height))

print(f"A gerar vídeo ({width}x{height}) com {len(frame_paths)} frames...")

# Como no passo anterior calculámos a média da distribuição (expected_dist),
# vamos usar a média global do vídeo como limiar de visibilidade.
# Valores acima da média indicam maior incerteza (oclusão).
threshold_visibilidade = np.mean(visibility)

# --- 4. LOOP DE DESENHO ---
for t in tqdm(range(len(frame_paths))):
    img = cv2.imread(frame_paths[t])

    # Extrair coordenadas e converter para píxeis
    y_norm, x_norm = tracks[t]
    px_x = int(x_norm * width)
    px_y = int(y_norm * height)

    # Lógica de cor (Verde para visível, Vermelho para ocluído/incerto)
    is_visible = visibility[t] < threshold_visibilidade
    color = (0, 255, 0) if is_visible else (0, 0, 255)

    # Desenhar o ponto central
    cv2.circle(img, (px_x, px_y), 6, color, -1)

    # Adicionar o número do frame para referência futura
    cv2.putText(img, f"Frame: {t}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    # Escrever no vídeo final
    video_out.write(img)

# Libertar a memória e fechar o ficheiro
video_out.release()
print(f"✅ Vídeo concluído e guardado em: {output_video_name}")