import cv2
import requests
import numpy as np
import matplotlib.pyplot as plt

url = 'https://img.freepik.com/free-photo/photo-stone-texture-pattern_58702-16052.jpg?semt=ais_incoming&w=740&q=80'

response = requests.get(url)

img_array = np.asarray(bytearray(response.content), dtype=np.uint8)

img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

if img is not None:
    cv2.circle(img, center=(150, 150), radius=10, color=(0, 0, 255), thickness=-1)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()
else:
    print("Erro: Não foi possível carregar a imagem. Verifica o URL.")