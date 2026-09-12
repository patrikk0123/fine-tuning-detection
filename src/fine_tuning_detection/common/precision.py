from copy import deepcopy

import torch
import torch.nn as nn


def _is_half_precision(dtype: torch.dtype) -> bool:
    return dtype.itemsize < torch.float32.itemsize


def at_least_float32_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Upcast half precision, leave float32 and above alone.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to upcast.

    Returns
    -------
    torch.Tensor
        The tensor at float32 or better.
    """
    if _is_half_precision(tensor.dtype):
        return tensor.float()
    return tensor


def at_least_float32_module(module: nn.Module) -> nn.Module:
    """Upcast half precision, leave float32 and above alone.

    Copies before casting, since `.float()` on a module mutates it in place.

    Parameters
    ----------
    module : nn.Module
        Module to upcast.

    Returns
    -------
    nn.Module
        The module at float32 or better.
    """
    if any(_is_half_precision(p.dtype) for p in module.parameters()):
        return deepcopy(module).float()
    return module
