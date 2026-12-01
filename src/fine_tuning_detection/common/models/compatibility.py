import logging
from typing import Optional

import torch.nn as nn

logger = logging.getLogger(__name__)


def _get_model_architecture(model: nn.Module) -> str:
    config = getattr(model, "config", None)
    if config is not None:
        architectures = getattr(config, "architectures", None)
        if architectures:
            return architectures[0]

    pretrained_cfg = getattr(model, "pretrained_cfg", None)
    if pretrained_cfg is not None:
        architecture = getattr(pretrained_cfg, "architecture", None)
        if architecture:
            return architecture

    return type(model).__name__


def _get_model_layer_count(model: nn.Module) -> Optional[int]:
    config = getattr(model, "config", None)
    if config is not None:
        return getattr(config, "num_hidden_layers", None)

    children = list(model.children())
    return len(children) if children else None


def _get_model_hidden_size(model: nn.Module) -> Optional[int]:
    config = getattr(model, "config", None)
    if config is not None:
        return getattr(config, "hidden_size", None)

    return getattr(model, "num_features", None)


def check_model_compatibility(
    base_model: nn.Module, child_model: nn.Module, same_hidden_size: bool = True
) -> bool:
    """Performs a sanity check to ensure the models are structurally compatible.

    Parameters
    ----------
    base_model : nn.Module
        Base model.
    child_model : nn.Module
        Child model.
    same_hidden_size : bool
        Whether the hidden sizes must match, by default True.

    Returns
    -------
    bool
        True if models are compatible, False otherwise.
    """
    base_architecture = _get_model_architecture(base_model)
    child_architecture = _get_model_architecture(child_model)

    if base_architecture != child_architecture:
        logger.error(
            f"Compatibility check fail: architecture mismatch [base: {base_architecture}, child: {child_architecture}].",
        )
        return False

    base_layer_count = _get_model_layer_count(base_model)
    child_layer_count = _get_model_layer_count(child_model)
    if (
        base_layer_count is not None
        and child_layer_count is not None
        and base_layer_count != child_layer_count
    ):
        logger.error(
            f"Compatibility check fail: layer count mismatch [base: {base_layer_count}, child: {child_layer_count}].",
        )
        return False

    if not same_hidden_size:
        return True

    base_dim = _get_model_hidden_size(base_model)
    child_dim = _get_model_hidden_size(child_model)
    if base_dim is not None and child_dim is not None and base_dim != child_dim:
        logger.error(
            f"Compatibility check fail: hidden size mismatch [base: {base_dim}, child: {child_dim}].",
        )
        return False

    return True
