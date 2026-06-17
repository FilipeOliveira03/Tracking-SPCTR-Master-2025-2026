import logging
from typing import Union

import torch
import torch.utils
import torch.utils.data

NoneType = type(None)

# 1. Substituímos o 'common' pela biblioteca nativa do Python
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('notebook_logs')

# 2. Corrigido o import para ser relativo, tal como no load_model.py
from .unet import UNet

def predict_segmentation_pt(model: torch.nn.Module, input_data: Union[torch.Tensor, list[torch.Tensor], list[dict[str, torch.Tensor]]]) -> torch.Tensor:
    """
    Do a prediction using a segmentation model (UNet, DeepLab, etc.)
    Note: If the input is a list or tuple then the output will be a list of dicts.
    The following formats are supported: [{"image", image_tensor1}, {"image", image_tensor2}, ... ] or
    [image_tensor1, image_tensor2, ... ] or batch tensor.

    :param model: a segmentation model that returns class logits
    :param input_data: the minibatch of input data with shape [(b, c, h, w]
    :return: a [b, nclasses, h, w] class logit tensor

    >>> from third_party.model_wrappers.unet import UNet
    >>> tensor = torch.zeros(2, 3, 50, 50)
    >>> predict_segmentation_pt(UNet(5), tensor).shape
    torch.Size([2, 5, 50, 50])
    >>> predict_segmentation_pt(UNet(5), list(tensor))[0]["class_masks"].shape
    torch.Size([5, 50, 50])
    """
    output_as_dict = False
    if isinstance(input_data, list) or isinstance(input_data, tuple):
        if len(input_data) > 0 and isinstance(input_data[0], dict):
            input_data = [images["image"] for images in input_data]
        input_data = torch.stack(input_data)
        output_as_dict = True
    assert isinstance(input_data, torch.Tensor)
    output = model(input_data)
    if output_as_dict:
        # Output is the List of dict style.
        output = [{"class_masks": t} for t in output]
    return output

# You can copy this code to your personal pipeline project or execute it here.
def logits_to_ids(logits: Union[torch.Tensor, list[torch.Tensor]]) -> torch.Tensor:
    """
    converts a tensor with class logits to class_ids by taking the max value of the logits dimension

    :param logits: Tensor of dimension [b, nclasses, h, w] containing the logits per class
        The first dimension (b) can also be a list. If the tensor has three dimensions it is assumed that it has shape [nclasses, h, w]
    :return:  Tensor of dimension [b, 1, h, w] containing class ids (index of the logit with the maximum value)

    >>> tensor = torch.zeros(1, 3, 3, 3)
    >>> tensor[0, 0, 0:4, 0:4] = 1
    >>> tensor[0, 0:2, 1, 1] = 0
    >>> tensor[0, 2, 1, 1] = 1
    >>> logits_to_ids(tensor)
    tensor([[[[0, 0, 0],
              [0, 2, 0],
              [0, 0, 0]]]])
    """
    if isinstance(logits, list):
        logits = torch.stack(logits, 0)
    if len(logits.shape) == 4:
        dim = 1
    elif len(logits.shape) == 3:
        dim = 0
    else:
        raise RuntimeError("Unknown amount of dimensions for performing this operation")
    ids = torch.argmax(logits, dim=dim, keepdim=True)
    return ids