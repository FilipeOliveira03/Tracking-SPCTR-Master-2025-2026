import os
import cv2

# --- CONFIGURAÇÕES DE INPUT E OUTPUT ---
# Define aqui os caminhos exatos para a tua pasta de frames e o vídeo final
INPUT_FRAMES_DIR = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/large_round_specimen/raw_video_frames/1'
OUTPUT_VIDEO_PATH = '/home/student/pythonproject_sem2/project_fixpoint/data/video/unannotated/large_round_specimen/video_1_with_frames.mp4'

# --- PARÂMETROS ---
START_FRAME = 0  # Frame inicial desejado
FPS = 30


def create_single_video():
    # 1. Obter e filtrar lista de frames
    if not os.path.exists(INPUT_FRAMES_DIR):
        print(f"Erro: O caminho de input não existe: {INPUT_FRAMES_DIR}")
        return

    frame_files = sorted([f for f in os.listdir(INPUT_FRAMES_DIR) if f.lower().endswith('.jpg')])

    # Aplica o frame inicial (slicing)
    frame_files = frame_files[START_FRAME:]

    if not frame_files:
        print("Nenhum frame encontrado para processar.")
        return

    # 2. Configurar o VideoWriter usando o primeiro frame da lista
    first_frame = cv2.imread(os.path.join(INPUT_FRAMES_DIR, frame_files[0]))
    height, width, _ = first_frame.shape

    # Garantir que a pasta de output existe
    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, FPS, (width, height))

    print(f"A iniciar gravação: {OUTPUT_VIDEO_PATH}")

    # 3. Processar frames
    for i, filename in enumerate(frame_files):
        img_path = os.path.join(INPUT_FRAMES_DIR, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Inserir o número do frame no topo esquerdo
        # Texto: número do frame atual (ajustado pelo START_FRAME)
        frame_number_text = f"Frame: {START_FRAME + i}"

        # cv2.putText(imagem, texto, posição, fonte, escala, cor, espessura)
        cv2.putText(img, frame_number_text, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        video_writer.write(img)

    video_writer.release()
    print("Vídeo concluído com sucesso!")


if __name__ == "__main__":
    create_single_video()