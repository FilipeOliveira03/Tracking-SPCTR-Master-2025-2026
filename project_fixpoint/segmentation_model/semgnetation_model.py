import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import math
from torchvision import transforms

from elements.load_model import create_unet_pt, load_model_pt
from elements.predict import predict_segmentation_pt, logits_to_ids


def extrair_numero(nome_ficheiro):
    numeros = ''.join(filter(str.isdigit, nome_ficheiro))
    return int(numeros) if numeros else 0


def calcular_area_ponta_sonda(mascara_numpy, id_classe_sonda=2):
    """
    Algoritmo geométrico para extrair a área exata da ponta da sonda ótica,
    conforme descrito no Apêndice B do paper.
    """
    mascara_sonda = (mascara_numpy == id_classe_sonda).astype(np.uint8)
    contornos, _ = cv2.findContours(mascara_sonda, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contornos:
        return 0.0

    # Extrair o maior contorno externo
    maior_contorno = max(contornos, key=cv2.contourArea)

    # Minimum Area Bounding Box para Correção de Perspetiva
    retangulo = cv2.minAreaRect(maior_contorno)
    (cx, cy), (W, H), angulo = retangulo

    if W == 0 or H == 0:
        return 0.0

    # Extração da Orientação: Assumimos o comprimento do eixo longitudinal L_px
    L_px = max(W, H)

    # Calibração Espacial: S = L_px / 50
    S = L_px / 50.0

    # Correção de Perspetiva: f = max(min(W,H)/max(W,H), 0.4)
    f = max(min(W, H) / max(W, H), 0.4)

    # Cálculo da Área da Ponta: A_px = pi * (3 * S) * (3 * S * f)
    A_px = math.pi * (3 * S) * (3 * S * f)

    return A_px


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

    # Redimensionar para 256x256 conforme o dataset original do paper
    imagem_redimensionada = cv2.resize(imagem_rgb, (256, 256))

    # CORREÇÃO: Aplicar a normalização padrão do PyTorch (ImageNet)
    transformacao = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    tensor_entrada = transformacao(imagem_redimensionada).unsqueeze(0)

    dispositivo = "cuda:0" if torch.cuda.is_available() else "cpu"
    tensor_entrada = tensor_entrada.to(dispositivo)

    # O modelo tem 3 classes: Background, Tissue, Probe
    modelo = create_unet_pt(num_channels=3, num_classes=3)
    load_model_pt(modelo, caminho_modelo)
    modelo.to(dispositivo)
    modelo.eval()

    with torch.no_grad():
        saida = predict_segmentation_pt(modelo, tensor_entrada)
        mascara = logits_to_ids(saida[0])

    # Remover dimensões extra para facilitar a manipulação
    mascara_numpy = np.squeeze(mascara.cpu().numpy().astype(np.uint8))

    # Definir IDs das classes (Verifica com o Robert se a ordem é esta)
    ID_FUNDO = 0
    ID_TECIDO = 1
    ID_SONDA = 2

    # Calcular a área geométrica da sonda
    area_sonda = calcular_area_ponta_sonda(mascara_numpy, id_classe_sonda=ID_SONDA)
    print(f"Área geométrica calculada da ponta da sonda: {area_sonda:.2f} px²")

    # Separar máscaras para visualização clara
    mascara_tecido = np.where(mascara_numpy == ID_TECIDO, 1, 0).astype(float)
    mascara_tecido[mascara_tecido == 0] = np.nan

    mascara_sonda_vis = np.where(mascara_numpy == ID_SONDA, 1, 0).astype(float)
    mascara_sonda_vis[mascara_sonda_vis == 0] = np.nan

    # Visualização
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("Imagem Original (256x256)")
    plt.imshow(imagem_redimensionada)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Segmentação: Tecido")
    plt.imshow(imagem_redimensionada)
    plt.imshow(mascara_tecido, cmap="Reds", alpha=0.6)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title(f"Segmentação: Sonda (Área: {area_sonda:.1f})")
    plt.imshow(imagem_redimensionada)
    plt.imshow(mascara_sonda_vis, cmap="Blues", alpha=0.6)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    inferir_mascara()