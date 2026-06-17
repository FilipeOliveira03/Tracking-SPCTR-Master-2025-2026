import os
import logging
from typing import Any

import torch
import torch.utils
import torch.utils.data

NoneType = type(None)

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('notebook_logs')

from .unet import UNet


def create_unet_pt(num_classes: int, num_channels: int, depth=5, start_filters=64) -> UNet:
    """
    Create a UNet model

    :param num_classes: the number of classes to use for this model
    :param num_channels: the number of channels to use for this model
    :param depth: depth of the 'U' of the Unet
    :param start_filters: initial amount of filters
    :return: a UNet model
    """
    model = UNet(num_classes=num_classes, in_channels=num_channels, depth=depth, start_filts=start_filters)
    return model


def load_model_pt(model: torch.nn.Module, path: str, strict: bool = True, force: bool = False) -> dict[str, Any]:
    """
    This method loads a model from path into the model object.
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

    if force:
        logger.error("Forced loading was requested, but 'dynamic_load_weights_pt' dependency was removed.")
        raise NotImplementedError("O force=True foi desativado porque dependia do módulo 'common'.")

    elif 'type' in data and not str(type(model)) == data['type']:
        # Validate model type if 'type' key exists
        logger.warning(f"The type in the file ({data['type']}) is different from the passed model ({type(model)}).")
        model.load_state_dict(model_weights, strict=strict)
        logger.info(f"Loaded model from {os.path.abspath(path)} with potential mismatches (strict={strict}).")
    else:
        model.load_state_dict(model_weights, strict=strict)
        logger.info(f"Loaded model from {os.path.abspath(path)} with strict={strict}.")

    return data