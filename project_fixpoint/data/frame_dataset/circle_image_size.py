import cv2
import requests
import numpy as np
import matplotlib.pyplot as plt

# 1. URL DIRETO da imagem
url = 'https://img.freepik.com/free-photo/photo-stone-texture-pattern_58702-16052.jpg?semt=ais_incoming&w=740&q=80'

# 2. Baixar a imagem
response = requests.get(url)

# 3. Converter para array NumPy
img_array = np.asarray(bytearray(response.content), dtype=np.uint8)

# 4. Decodificar a imagem
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

# VERIFICAÇÃO DE SEGURANÇA
if img is not None:
    # 5. Desenhar o círculo (BGR: Vermelho é 0,0,255)
    cv2.circle(img, center=(150, 150), radius=10, color=(0, 0, 255), thickness=-1)

    # 6. CONVERSÃO IMPORTANTE: OpenCV (BGR) -> Matplotlib (RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 7. EXIBIÇÃO CORRETA: usar imshow em vez de plot
    plt.imshow(img_rgb)
    plt.axis('off') # Opcional: esconde os eixos com números
    plt.show()
else:
    print("Erro: Não foi possível carregar a imagem. Verifica o URL.")