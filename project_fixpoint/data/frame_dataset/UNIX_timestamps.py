import os
import json
import pandas as pd
import cv2
import matplotlib.pyplot as plt

# --- 1. CONFIGURAÇÃO DE CAMINHOS ---
# Ajuste estes nomes de pastas conforme a sua estrutura real
base_dir = "/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/data"
frames_dir = "/media/public_data/datasets/internal/image/tracking/FixPoint/CONFIDENTIAL_spctr_first-annotated-data_19-02-26/frames"
annotations_dir = os.path.join(base_dir, "annotations")
csv_path = os.path.join(base_dir, "tracking_points.csv")

df_tracking = pd.read_csv(csv_path)
print("Colunas detetadas:", df_tracking.columns.tolist())

def load_dataset():
    # --- 2. ORGANIZAÇÃO CRONOLÓGICA ---
    # Listar e ordenar ficheiros (o timestamp garante a ordem correta)
    all_frames = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
    all_jsons = sorted([f for f in os.listdir(annotations_dir) if f.endswith('.json')])

    # Carregar o resumo de tracking (CSV)
    df_tracking = pd.read_csv(csv_path)

    print(f"✅ Dataset carregado!")
    print(f"Total de Frames: {len(all_frames)}")
    print(f"Total de JSONs: {len(all_jsons)}")

    return all_frames, all_jsons, df_tracking


def get_frame_data(index, all_frames, all_jsons, df_tracking):
    """Extrai todos os dados de um índice específico usando a coluna correta"""

    frame_name = all_frames[index]
    json_name = frame_name.replace('.jpg', '.json')

    # 1. Carregar Imagem
    img_path = os.path.join(frames_dir, frame_name)
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. Carregar JSON
    json_path = os.path.join(annotations_dir, json_name)
    with open(json_path, 'r') as f:
        full_annotation = json.load(f)

    # 3. Filtrar CSV usando a coluna 'frame' (confirmada pelo seu log)
    # Alteração aqui: de 'frame_idx' para 'frame'
    frame_points = df_tracking[df_tracking['frame'] == index]

    return image, full_annotation, frame_points

# --- EXECUÇÃO ---

frames, jsons, df = load_dataset()

# Aceder ao PRIMEIRO conjunto (Índice 0)
img, annotation, points = get_frame_data(0, frames, jsons, df)

# --- VISUALIZAÇÃO ---
plt.figure(figsize=(12, 7))
plt.imshow(img)

# Desenhar pontos do CSV sobre a imagem
for _, row in points.iterrows():
    if row['visibility'] > 0:  # Apenas se estiver visível ou ocluso
        color = 'lime' if row['visibility'] == 2 else 'yellow'
        plt.scatter(row['x'], row['y'], c=color, s=40, edgecolors='black')

plt.title(f"Visualizando: {frames[0]}\nPontos ativos: {len(points[points['visibility'] > 0])}")
plt.axis('off')
plt.show()

# Exemplo de acesso ao JSON
print("\n--- Metadados do Primeiro JSON ---")
print(json.dumps(annotation, indent=2)[:500] + "...")  # Mostra os primeiros 500 caracteres