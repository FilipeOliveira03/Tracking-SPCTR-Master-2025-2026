import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
import random
from PIL import Image

# 1. Configuração Inicial
image_path = "/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames/image_02000.jpg"
image_size = 256
H, W = image_size, image_size

img_pil = Image.open(image_path).convert("RGB").resize((image_size, image_size))
img_tensor = T.ToTensor()(img_pil)  # Imagem no intervalo [0, 1]

# O teu código assume que as imagens entram na função no intervalo [-1, 1]
frames = (img_tensor.unsqueeze(0) * 2.0) - 1.0

# Mock de coordenadas e visibilidade (para a função correr com a tua assinatura exata)
coords = torch.zeros(1, 1, 2)
visibility = torch.zeros(1, 1)


# 2. A TUA Função Modificada
def apply_augmentations(frames, coords, visibility, light_aug=False, roll_aug=False, image_size=256):
    frames_out = frames.clone()
    coords_out = coords.clone()
    visibility_out = visibility.clone()

    if light_aug:
        frames_01 = (frames_out + 1.0) / 2.0

        # Aplica Cor
        jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
        frames_01 = jitter(frames_01)

        # Aplica Desfoque
        blur = T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 1.5))
        frames_01 = blur(frames_01)

        frames_out = (frames_01 * 2.0) - 1.0

    if roll_aug:
        t_frames = frames_out.shape[0]
        h, w = image_size, image_size

        # Valores fixos de deslocamento para a imagem da apresentação
        shift_x = int(w * -0.25)
        shift_y = int(h * 0.15)

        for t in range(t_frames):
            # O teu Roll
            frames_out[t] = torch.roll(frames_out[t], shifts=(shift_y, shift_x), dims=(1, 2))

           

            # Atualização de coordenadas que já tinhas
            coords_out[t, :, 0] = (coords_out[t, :, 0] + shift_y) % h
            coords_out[t, :, 1] = (coords_out[t, :, 1] + shift_x) % w

    return frames_out, coords_out, visibility_out


# 3. Gerar os 3 estados usando a tua função
# Imagem 1: Original
img_original = frames[0]

# Imagem 2: Appearance
frames_app, _, _ = apply_augmentations(frames, coords, visibility, light_aug=True, roll_aug=False)
img_app = frames_app[0]

# Imagem 3: Roll
frames_roll, _, _ = apply_augmentations(frames, coords, visibility, light_aug=False, roll_aug=True)
img_roll = frames_roll[0]

# 4. Plot Limpo para a Apresentação (Textos por baixo)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

titles = ["Original", "Appearance", "Roll"]
images = [img_original, img_app, img_roll]

for t in range(3):
    # Converter de volta de [-1, 1] para [0, 1] e para o formato [H, W, C]
    img_np = ((images[t] + 1.0) / 2.0).permute(1, 2, 0).numpy()
    img_np = np.clip(img_np, 0, 1)

    axes[t].imshow(img_np)

    # Colocar o texto por baixo, a negrito
    axes[t].set_xlabel(titles[t], fontsize=22, fontweight='bold', labelpad=15)

    # Remover totalmente eixos e bordas (fica apenas a imagem pura flutuante com a legenda)
    axes[t].set_xticks([])
    axes[t].set_yticks([])
    for spine in axes[t].spines.values():
        spine.set_visible(False)

plt.tight_layout()
plt.show()