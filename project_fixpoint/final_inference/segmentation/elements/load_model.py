import os

from typing import Iterable, Union, Set, Any, Optional, Any, Callable, Sized

import torch
import torch.utils
import torch.utils.data

NoneType = type(None)

from common import get_logger

from common.elements.model.basic import dynamic_load_weights_pt
logger = get_logger('notebook_logs')


from third_party.model_wrappers.unet import UNet

def create_unet_pt(num_classes: int, num_channels: int, depth=5, start_filters=64) -> UNet:
    """
    Create a UNet model

    :param num_classes: the number of classes to use for this model
    :param num_channels: the number of channels to use for this model
    :param depth: depth of the 'U' of the Unet
    :param start_filters: initial amount of filters
    :return: a UNet model

    >>> type(create_unet_pt(5, 3))
    <class 'third_party.model_wrappers.unet.UNet'>
    """
    model = UNet(num_classes=num_classes, in_channels=num_channels, depth=depth, start_filts=start_filters)
    return model

def load_model_pt(model: torch.nn.Module, path: str, strict: bool = True, force: bool = False) -> dict[str, Any]:
    """
    This method loads a model from path into the model object.

    :param model: a PyTorch model object with empty/random weights.
        Note: The weights from path are written this input parameter.
    :param path: path to the model saved with :meth:~`elements.basic.save_model.save_model_pt`.
    :param strict: ignores the weights for the head of the model if for example the num_classes don't match in the pretrained weights and the passed model
    :param force: if True handle potential mismatches by skipping incompatible layers while loading in the weights.
    :returns: the raw dictionary contents from path.

    >>> from common.elements.legacy.dataset import Dataset, DatasetInfo, get_dataset_info
    >>> from common.elements.model.torch_models.lenet import LeNet
    >>> from collections import OrderedDict
    >>> d = load_model_pt(LeNet(), get_dataset_info(Dataset.CIFAR10, DatasetInfo.MODEL))
    >>> isinstance(d['model'], OrderedDict)
    True
    """
    # Load the checkpoint data
    data = torch.load(path, map_location=torch.device('cpu'))

    # Ensure the checkpoint contains the required keys
    if 'model' not in data:
        logger.warning("The checkpoint file is missing the 'model' key.")
        model_weights = data
    else:
        model_weights = data['model']

    if 'type' not in data:
        logger.warning("The checkpoint file does not contain a 'type' key. Skipping type validation.")

    # Handle forced loading with dynamic mismatch resolution (https://stackoverflow.com/questions/67838192/size-mismatch-runtime-error-when-trying-to-load-a-pytorch-model)
    if force:
        dynamic_load_weights_pt(model, weights=data)
        logger.info(f"Loaded model with dynamic mismatch resolution from {os.path.abspath(path)}.")
    elif 'type' in data and not str(type(model)) == data['type']:
        # Validate model type if 'type' key exists
        logger.warning(f"The type in the file ({data['type']}) is different from the passed model ({type(model)}).")
        model.load_state_dict(model_weights, strict=strict)
        logger.info(f"Loaded model from {os.path.abspath(path)} with potential mismatches (strict={strict}).")
    else:
        # Normal weight loading
        model.load_state_dict(model_weights, strict=strict)
        logger.info(f"Loaded model from {os.path.abspath(path)} with strict={strict}.")

    return data

