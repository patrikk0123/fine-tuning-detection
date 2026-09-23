from typing import Callable, Optional

import torch.nn as nn
from transformers import (
    GPT2LMHeadModel,
    GPTNeoXForCausalLM,
    LlamaForCausalLM,
    MistralForCausalLM,
    Qwen2ForCausalLM,
)

type LayerSelector = Callable[[nn.Module], list[nn.Module]]

MODEL_LAYERS_REGISTRY: dict[type, LayerSelector] = {
    LlamaForCausalLM: lambda m: list(m.model.layers),
    MistralForCausalLM: lambda m: list(m.model.layers),
    Qwen2ForCausalLM: lambda m: list(m.model.layers),
    GPT2LMHeadModel: lambda m: list(m.transformer.h),
    GPTNeoXForCausalLM: lambda m: list(m.gpt_neox.layers),
}


def context_length(model: nn.Module) -> Optional[int]:
    """The longest input the model has positions for."""
    config = getattr(model, "config", None)
    return getattr(config, "max_position_embeddings", None)


def vocabulary_size(model: nn.Module) -> Optional[int]:
    """The number of tokens the model has an embedding for."""
    config = getattr(model, "config", None)
    return getattr(config, "vocab_size", None)


def get_layers(model: nn.Module) -> list[nn.Module]:
    for cls in type(model).__mro__:
        if cls in MODEL_LAYERS_REGISTRY:
            return MODEL_LAYERS_REGISTRY[cls](model)
    raise ValueError(f"{type(model).__name__!r} is not registered.")


def resolve_layers(
    model: nn.Module, indices: Optional[list[int]] = None
) -> dict[int, nn.Module]:
    """The layers that will be traced."""
    layers = get_layers(model)
    traced = indices or list(range(len(layers)))
    out_of_range = [i for i in traced if not 0 <= i < len(layers)]
    if out_of_range:
        raise ValueError(
            f"Layer indices {out_of_range} out of range for {len(layers)} layers."
        )
    return {i: layers[i] for i in traced}
