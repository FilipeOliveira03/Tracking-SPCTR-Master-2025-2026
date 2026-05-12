import torch
import torch.nn as nn
from tapnet.tapnext.tapnext_torch import TAPNext

from paths.get_path import get_weights_tapnextpp

modelo = TAPNext(image_size=(256,256))

ckpt_path = get_weights_tapnextpp()
ckpt = torch.load(ckpt_path, map_location='cpu')
modelo.load_state_dict({k.replace('tapnext.', ''): v for k, v in ckpt['state_dict'].items()})


for param in modelo.parameters():
    param.requires_grad = False

refinement_layer = nn.Linear(2, 2)
nn.init.eye_(refinement_layer.weight)
nn.init.zeros_(refinement_layer.bias)

modelo.coordinate_head = nn.Sequential(
    modelo.coordinate_head,
    refinement_layer
)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, modelo.parameters()),
    lr=1e-4
)

print(modelo.coordinate_head)