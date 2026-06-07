import os
import cv2
import pandas as pd
import tqdm

# ==========================================
# 1. Definição de Caminhos (Paths)
# ==========================================
csv_path = "/home/student/pythonproject_sem2/project_fixpoint/data/video/tracking_output/tapnextpp_3lay_vishead_48frames_lightrollaug/25/large_round_specimen/1/tracking_large_round_specimen_1_predictions.csv"
frames_dir = "/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/large_round_specimen/raw_video_frames/1"
output_dir = "/home/student/pythonproject_sem2/project_fixpoint/data/video/annotated/video_presentation"
output_path = os.path.join(output_dir, "probe_tip_tracking.mp4")

# ==========================================
# 2. Parâmetros do Vídeo
# ==========================================
INITIAL_FRAME = 980
NUMBER_TOTAL_FRAMES = 1000
OUTPUT_RES = (2048, 1536)  # Resolução usada no script original para gravar o CSV
FPS = 24


def generate_probe_video():
    # Criar a pasta de destino caso não exista
    os.makedirs(output_dir, exist_ok=True)

    # Carregar o CSV com as predições
    print(f"A carregar coordenadas do CSV...")
    df = pd.read_csv(csv_path)

    # Listar e ordenar todos os frames na pasta
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith(('.jpg', '.png'))])

    # Isolar apenas os 1000 frames pretendidos a partir do frame 980
    selected_frames = frame_files[INITIAL_FRAME: INITIAL_FRAME + NUMBER_TOTAL_FRAMES]

    # Configurar o VideoWriter do OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, FPS, OUTPUT_RES)

    print(f"A compilar vídeo ({len(selected_frames)} frames) apenas com a ponta do probe...")

    # Iterar sobre os frames selecionados
    for i, frame_name in enumerate(tqdm.tqdm(selected_frames)):
        current_frame_num = INITIAL_FRAME + i
        img_path = os.path.join(frames_dir, frame_name)

        # Ler e redimensionar o frame (importante para as coordenadas do CSV baterem certo)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Aviso: Não foi possível ler a imagem {img_path}")
            continue

        frame = cv2.resize(frame, OUTPUT_RES, interpolation=cv2.INTER_LINEAR)

        # Adicionar o número do frame no canto superior esquerdo
        cv2.putText(frame, f'frame: {current_frame_num}', (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        # Filtrar o DataFrame para obter as coordenadas deste frame específico
        frame_data = df[df['frame'] == current_frame_num]

        if not frame_data.empty:
            # Selecionar apenas o ponto do probe (point_id == 0)
            probe_data = frame_data[frame_data['point_id'] == 0]

            if not probe_data.empty:
                row = probe_data.iloc[0]
                x = int(row['x'])
                y = int(row['y'])
                visibility = row['visibility']

                # Desenhar o ponto apenas se estiver visível (visibility == 2 no teu código base)
                if visibility == 2:
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Escrever o frame processado no vídeo
        out.write(frame)

    # Libertar recursos
    out.release()
    print(f"\nVídeo guardado com sucesso em:\n{output_path}")


if __name__ == "__main__":
    generate_probe_video()