import logging

from transformers import PreTrainedConfig, PreTrainedModel

logger = logging.getLogger(__name__)


def _get_model_architecture(cfg: PreTrainedConfig, default: str) -> str:
    architectures = getattr(cfg, "architectures", None)
    return architectures[0] if architectures else default


def _get_model_layer_count(cfg: PreTrainedConfig) -> int:
    return getattr(cfg, "num_hidden_layers", 0)


def _get_model_hidden_size(cfg: PreTrainedConfig) -> int:
    return getattr(cfg, "hidden_size", 0)


def check_model_compatibility(
    base_model: PreTrainedModel, candidate_model: PreTrainedModel
) -> bool:
    """Performs a sanity check to ensure the models are structurally compatible.

    Parameters
    ----------
    base_model : PreTrainedModel
        Base model.
    candidate_model : PreTrainedModel
        Candidate model.

    Returns
    -------
    bool
        True if models are compatible, False otherwise.
    """
    base_cfg = base_model.config
    candidate_cfg = candidate_model.config

    base_architecture = _get_model_architecture(base_cfg, "Base")
    candidate_architecture = _get_model_architecture(candidate_cfg, "Candidate")

    if base_architecture != candidate_architecture:
        logger.error(
            f"Compatibility check fail: architecture mismatch [base: {base_architecture}, candidate: {candidate_architecture}].",
        )
        return False

    base_layer_count = _get_model_layer_count(base_cfg)
    candidate_layer_count = _get_model_layer_count(candidate_cfg)
    if base_layer_count != candidate_layer_count:
        logger.error(
            f"Compatibility check fail: layer count mismatch [base: {base_layer_count}, candidate: {candidate_layer_count}].",
        )
        return False

    base_dim = _get_model_hidden_size(base_cfg)
    candidate_dim = _get_model_hidden_size(candidate_cfg)
    if base_dim != candidate_dim:
        logger.error(
            f"Compatibility check fail: hidden size mismatch [base: {base_dim}, candidate: {candidate_dim}].",
        )
        return False

    return True
