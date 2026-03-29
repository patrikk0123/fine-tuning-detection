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
    base_model: nn.Module, candidate_model: nn.Module
) -> bool:
    """Performs a sanity check to ensure the models are structurally compatible.

    Parameters
    ----------
    base_model : nn.Module
        Base model.
    candidate_model : nn.Module
        Candidate model.

    Returns
    -------
    bool
        True if models are compatible, False otherwise.
    """
    base_architecture = _get_model_architecture(base_model)
    candidate_architecture = _get_model_architecture(candidate_model)

    if base_architecture != candidate_architecture:
        logger.error(
            f"Compatibility check fail: architecture mismatch [base: {base_architecture}, candidate: {candidate_architecture}].",
        )
        return False

    base_layer_count = _get_model_layer_count(base_model)
    candidate_layer_count = _get_model_layer_count(candidate_model)
    if (
        base_layer_count is not None
        and candidate_layer_count is not None
        and base_layer_count != candidate_layer_count
    ):
        logger.error(
            f"Compatibility check fail: layer count mismatch [base: {base_layer_count}, candidate: {candidate_layer_count}].",
        )
        return False

    base_dim = _get_model_hidden_size(base_model)
    candidate_dim = _get_model_hidden_size(candidate_model)
    if base_dim is not None and candidate_dim is not None and base_dim != candidate_dim:
        logger.error(
            f"Compatibility check fail: hidden size mismatch [base: {base_dim}, candidate: {candidate_dim}].",
        )
        return False

    return True
