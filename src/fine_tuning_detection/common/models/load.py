import logging
from typing import Optional, Tuple, cast

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)


type LoadKwargs = dict[str, torch.dtype | str]


def transformers_load_tokenizer(
    model_name: str, revision: Optional[str] = None
) -> PreTrainedTokenizerBase:
    """Loads a tokenizer from HuggingFace or local path.

    Parameters
    ----------
    model_name : str
        HuggingFace model name or local path.
    revision : Optional[str]
        HuggingFace commit hash, tag or branch, by default None (latest).

    Returns
    -------
    PreTrainedTokenizerBase
        The tokenizer.
    """
    logger.info(f"Loading tokenizer : {model_name!r}")
    return cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(model_name, revision=revision),
    )


def transformers_load_model(
    model_name: str,
    device: str = "cpu",
    load_kwargs: Optional[LoadKwargs] = None,
    revision: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Loads model and its tokenizer from HuggingFace or local path.

    Parameters
    ----------
    model_name : str
        HuggingFace model name or local path.
    device : str
        "cuda", "mps", or "cpu", by default "cpu".
    load_kwargs : Optional[LoadKwargs]
        Extra kwargs forwarded to AutoModelForCausalLM.from_pretrained, by default None.
    revision : Optional[str]
        HuggingFace commit hash, tag or branch, by default None (latest).

    Returns
    -------
    Tuple[PreTrainedModel, PreTrainedTokenizerBase]
        Tuple of (model, tokenizer).
    """
    default_kwargs = {"dtype": torch.float32, "device_map": device}
    kwargs = default_kwargs | (load_kwargs or {})

    tokenizer = transformers_load_tokenizer(model_name, revision)

    logger.info(f"Loading model     : {model_name!r}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, **kwargs
    )

    return model, tokenizer


def transformers_load_merged_adapter(
    adapter_name: str,
    base_name: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    revision: Optional[str] = None,
    base_revision: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Loads a LoRA adapter and merges it into its base model.

    Parameters
    ----------
    adapter_name : str
        HuggingFace adapter name or local path.
    base_name : str
        HuggingFace base model name or local path.
    device : str
        "cuda", "mps", or "cpu", by default "cpu".
    dtype : torch.dtype
        Torch datatype to merge in, by default float32.
    revision : Optional[str]
        Adapter revision, by default None (latest).
    base_revision : Optional[str]
        Base model revision, by default None (latest).

    Returns
    -------
    Tuple[PreTrainedModel, PreTrainedTokenizerBase]
        (merged model, tokenizer).
    """
    tokenizer = transformers_load_tokenizer(base_name, base_revision)

    logger.info(f"Loading base      : {base_name!r}")
    base = AutoModelForCausalLM.from_pretrained(
        base_name, revision=base_revision, dtype=dtype, device_map="cpu"
    )

    logger.info(f"Merging adapter   : {adapter_name!r}")
    adapted = PeftModel.from_pretrained(
        base, adapter_name, revision=revision, torch_device="cpu"
    )
    merged = adapted.merge_and_unload().to(device)

    return merged, tokenizer


def transformers_load_model_pair(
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
    device : str
        "cuda", "mps", or "cpu", by default "cpu".
    load_kwargs : Optional[LoadKwargs]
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
