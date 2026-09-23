from dataclasses import dataclass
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

type LayerPartNames = tuple[str, str, str]


@dataclass(frozen=True)
class Architecture:
    """Model architecture parts.

    Attributes
    ----------
    layers : LayerSelector
        Returns the decoder layers in order.
    parts : Optional[LayerPartNames]
        Names of the attention, the post-attention norm ,and the MLP of one decoder layer.
    """

    layers: LayerSelector
    parts: Optional[LayerPartNames] = None


LLAMA_PARTS: LayerPartNames = ("self_attn", "post_attention_layernorm", "mlp")

ARCHITECTURE_REGISTRY: dict[type, Architecture] = {
    LlamaForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    MistralForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    Qwen2ForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    GPT2LMHeadModel: Architecture(
        lambda m: list(m.transformer.h), ("attn", "ln_2", "mlp")
    ),
    GPTNeoXForCausalLM: Architecture(lambda m: list(m.gpt_neox.layers)),
}


def architecture_of(model: nn.Module) -> Architecture:
    """Looks up the model's architecture."""
    for cls in type(model).__mro__:
        if cls in ARCHITECTURE_REGISTRY:
            return ARCHITECTURE_REGISTRY[cls]
    raise ValueError(f"{type(model).__name__!r} is not registered.")


def layer_part_names(model: nn.Module) -> LayerPartNames:
    """Names of one decoder layer's attention, norm and MLP."""
    parts = architecture_of(model).parts
    if parts is None:
        raise ValueError(f"{type(model).__name__!r}: layer parts are not registered.")

    return parts


def context_length(model: nn.Module) -> Optional[int]:
    """The longest input the model has positions for."""
    config = getattr(model, "config", None)
    return getattr(config, "max_position_embeddings", None)


def vocabulary_size(model: nn.Module) -> Optional[int]:
    """The number of tokens the model has an embedding for."""
    config = getattr(model, "config", None)
    return getattr(config, "vocab_size", None)


def get_layers(model: nn.Module) -> list[nn.Module]:
    return architecture_of(model).layers(model)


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
