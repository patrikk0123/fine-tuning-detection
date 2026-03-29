from typing import Callable

import torch.nn as nn
from transformers import (
    GPT2LMHeadModel,
    GPTNeoXForCausalLM,
    LlamaForCausalLM,
    MistralForCausalLM,
)

LayerSelector = Callable[[nn.Module], list[nn.Module]]

MODEL_LAYERS_REGISTRY: dict[type, LayerSelector] = {
    LlamaForCausalLM: lambda m: list(m.model.layers),
    MistralForCausalLM: lambda m: list(m.model.layers),
    GPT2LMHeadModel: lambda m: list(m.transformer.h),
    GPTNeoXForCausalLM: lambda m: list(m.gpt_neox.layers),
}


def get_layers(model: nn.Module) -> list[nn.Module]:
    for cls in type(model).__mro__:
        if cls in MODEL_LAYERS_REGISTRY:
            return MODEL_LAYERS_REGISTRY[cls](model)
    raise ValueError(f"{type(model).__name__!r} is not registered.")
