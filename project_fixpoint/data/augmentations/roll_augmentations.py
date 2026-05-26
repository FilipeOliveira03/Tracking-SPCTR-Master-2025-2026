import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image

image_path = "/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/frames/pork_belly/frames/image_02000.jpg"

T_frames = 3
image_size = 256
H, W = image_size, image_size

img_pil = Image.open(image_path).convert("RGB").resize((image_size, image_size))
img_tensor = T.ToTensor()(img_pil)

frames = img_tensor.unsqueeze(0).repeat(T_frames, 1, 1, 1)

shifts_x = [0, int(W * 0.15), int(W * 0.25)]
shift_y = 0

for t in range(T_frames):
    sx = shifts_x[t]
    frames[t] = torch.roll(frames[t], shifts=(shift_y, sx), dims=(1, 2))

fig, axes = plt.subplots(1, T_frames, figsize=(15, 5))

titles = ["Frame 1\n(Original)", "Frame 2\n(Mid Roll)", "Frame 3\n(Wrapped)"]

for t in range(T_frames):
    img_np = frames[t].permute(1, 2, 0).numpy()
    axes[t].imshow(img_np)
    axes[t].set_title(titles[t])
    axes[t].axis('off')

plt.tight_layout()
plt.show()