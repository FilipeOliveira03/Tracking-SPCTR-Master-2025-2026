import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from elements.load_model import create_unet_pt, load_model_pt
from elements.predict import predict_segmentation_pt, logits_to_ids


def extrair_numero(nome_ficheiro):
    numeros = ''.join(filter(str.isdigit, nome_ficheiro))
    return int(numeros) if numeros else 0


def inferir_mascara():
    pasta_imagens = "/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/small_specimen/raw_video_frames/1"
    caminho_modelo = "/home/student/pythonproject_sem2/project_fixpoint/segmentation_model/unet_segmentation_model_robert.pth"

    ficheiros = [f for f in os.listdir(pasta_imagens) if f.endswith('.jpg')]
    ficheiros.sort(key=extrair_numero)

    indice_imagem = 412
    caminho_imagem = os.path.join(pasta_imagens, ficheiros[indice_imagem])
    print(f"A processar a imagem: {caminho_imagem}")

    imagem_bgr = cv2.imread(caminho_imagem)
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    imagem_redimensionada = cv2.resize(imagem_rgb, (256, 256))

    dados_entrada = np.moveaxis(imagem_redimensionada, 2, 0).astype(np.float32) / 255.0
    tensor_entrada = torch.from_numpy(dados_entrada).unsqueeze(0)

    dispositivo = "cuda:0" if torch.cuda.is_available() else "cpu"
    tensor_entrada = tensor_entrada.to(dispositivo)

    modelo = create_unet_pt(num_channels=3, num_classes=3)
    load_model_pt(modelo, caminho_modelo)
    modelo.to(dispositivo)
    modelo.eval()

    with torch.no_grad():
        saida = predict_segmentation_pt(modelo, tensor_entrada)
        mascara = logits_to_ids(saida[0])

    mascara_numpy = mascara.cpu().numpy().astype(np.uint8)

    # CORREÇÃO: Remover a dimensão extra de tamanho 1 (passa de 1,256,256 para 256,256)
    mascara_numpy = np.squeeze(mascara_numpy)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Imagem Original")
    plt.imshow(imagem_redimensionada)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Máscara de Segmentação")
    plt.imshow(imagem_redimensionada)
    plt.imshow(mascara_numpy, cmap="jet", alpha=0.5)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    inferir_mascara()