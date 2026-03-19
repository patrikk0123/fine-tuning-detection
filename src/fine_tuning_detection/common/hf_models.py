import logging
from typing import Optional, Tuple, cast

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)


type LoadKwargs = dict[str, torch.dtype | str]


def load_model_pair(
    base_name: str,
    candidate_name: str,
    device: str = "cpu",
    load_kwargs: Optional[LoadKwargs] = None,
) -> Tuple[PreTrainedModel, PreTrainedModel, PreTrainedTokenizerBase]:
    """Loads model pair from HuggingFace or local path.

    Parameters
    ----------
    base_name : str
        HuggingFace model name or local path for the base model.
    candidate_name : str
        HuggingFace model name or local path for the candidate model.
    device : str, optional
        "cuda", "mps", or "cpu", by default "cpu".
    load_kwargs : Optional[LoadKwargs], optional
        Extra kwargs forwarded to AutoModelForCausalLM.from_pretrained, by default None.

    Returns
    -------
    Tuple[PreTrainedModel, PreTrainedModel, PreTrainedTokenizerBase]
        Tuple of (base_model, candidate_model, tokenizer).
    """
    default_kwargs = {"dtype": torch.float32, "device_map": device}
    kwargs = default_kwargs | (load_kwargs or {})

    logger.info(f"Loading base tokenizer  : {base_name!r}")
    tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(base_name))

    logger.info(f"Loading base model : {base_name!r}")
    base_model = AutoModelForCausalLM.from_pretrained(base_name, **kwargs)

    logger.info(f"Loading candidate model : {candidate_name!r}")
    candidate_model = AutoModelForCausalLM.from_pretrained(candidate_name, **kwargs)

    return base_model, candidate_model, tokenizer
