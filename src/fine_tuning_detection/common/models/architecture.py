from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from transformers import (
    Gemma3ForCausalLM,
    GPT2LMHeadModel,
    GPTNeoXForCausalLM,
    GraniteForCausalLM,
    GraniteMoeForCausalLM,
    GraniteMoeHybridForCausalLM,
    LlamaForCausalLM,
    MistralForCausalLM,
    Olmo2ForCausalLM,
    OlmoForCausalLM,
    Phi3ForCausalLM,
    PreTrainedConfig,
    PreTrainedModel,
    Qwen2ForCausalLM,
    Qwen3ForCausalLM,
    SmolLM3ForCausalLM,
)

type LayerSelector = Callable[[nn.Module], list[nn.Module]]

type ValueColumns = Callable[[PreTrainedConfig], slice]

type ResidualMultiplier = Callable[[PreTrainedConfig], float]


@dataclass(frozen=True)
class LayerPartNames:
    """Names of a decoder layer's sub-modules.

    y = x + residual_multiplier * attention_output_norm(attention(...))
    z = y + residual_multiplier * mlp_output_norm(mlp(mlp_norm(y)))

    Attributes
    ----------
    attention : str
        The self-attention.
    mlp : str
        The MLP (or mixture of experts).
    mlp_norm : Optional[str]
        Norm on the MLP input.
    attention_output_norm : Optional[str]
        Norm on the attention output, before the residual.
    mlp_output_norm : Optional[str]
        Norm on the MLP output, before the residual.
    """

    attention: str
    mlp: str
    mlp_norm: Optional[str] = None
    attention_output_norm: Optional[str] = None
    mlp_output_norm: Optional[str] = None


def _all_columns(_config: PreTrainedConfig) -> slice:
    return slice(None)


def _unscaled(_config: PreTrainedConfig) -> float:
    return 1.0


@dataclass(frozen=True)
class Architecture:
    """Model architecture parts.

    Attributes
    ----------
    layers : LayerSelector
        Returns the decoder layers in order.
    parts : Optional[LayerPartNames]
        Names of decoder layer's sub-modules.
    value_projection : Optional[str]
        Name of decoder layer's value projection, possibly fused with queries and keys.
    value_columns : ValueColumns
        Output features of the value projection that hold the values.
    residual_multiplier : ResidualMultiplier
        Scale on sublayer's output before the residual.
    """

    layers: LayerSelector
    parts: Optional[LayerPartNames] = None
    value_projection: Optional[str] = "self_attn.v_proj"
    value_columns: ValueColumns = _all_columns
    residual_multiplier: ResidualMultiplier = _unscaled


LLAMA_PARTS = LayerPartNames("self_attn", "mlp", mlp_norm="post_attention_layernorm")


OLMO2_PARTS = LayerPartNames(
    "self_attn",
    "mlp",
    attention_output_norm="post_attention_layernorm",
    mlp_output_norm="post_feedforward_layernorm",
)

GEMMA3_PARTS = LayerPartNames(
    "self_attn",
    "mlp",
    mlp_norm="pre_feedforward_layernorm",
    attention_output_norm="post_attention_layernorm",
    mlp_output_norm="post_feedforward_layernorm",
)


def _granite_residual_multiplier(config: PreTrainedConfig) -> float:
    return config.residual_multiplier


def _phi3_value_columns(config: PreTrainedConfig) -> slice:
    """Values follow the queries and keys."""
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    return slice(
        (config.num_attention_heads + config.num_key_value_heads) * head_dim, None
    )


def _gpt2_value_columns(config: PreTrainedConfig) -> slice:
    """Values are the last third."""
    return slice(2 * config.n_embd, None)


ARCHITECTURE_REGISTRY: dict[type, Architecture] = {
    LlamaForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    MistralForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    Qwen2ForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    Qwen3ForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    SmolLM3ForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    OlmoForCausalLM: Architecture(lambda m: list(m.model.layers), LLAMA_PARTS),
    Olmo2ForCausalLM: Architecture(lambda m: list(m.model.layers), OLMO2_PARTS),
    Gemma3ForCausalLM: Architecture(lambda m: list(m.model.layers), GEMMA3_PARTS),
    GraniteForCausalLM: Architecture(
        lambda m: list(m.model.layers),
        LLAMA_PARTS,
        residual_multiplier=_granite_residual_multiplier,
    ),
    GraniteMoeForCausalLM: Architecture(
        lambda m: list(m.model.layers),
        LayerPartNames(
            "self_attn", "block_sparse_moe", mlp_norm="post_attention_layernorm"
        ),
        residual_multiplier=_granite_residual_multiplier,
    ),
    # dense, attention-only configs (e.g. granite-4.0-350m), no experts or Mamba layers
    GraniteMoeHybridForCausalLM: Architecture(
        lambda m: list(m.model.layers),
        LayerPartNames("self_attn", "shared_mlp", mlp_norm="post_attention_layernorm"),
        residual_multiplier=_granite_residual_multiplier,
    ),
    Phi3ForCausalLM: Architecture(
        lambda m: list(m.model.layers),
        LLAMA_PARTS,
        value_projection="self_attn.qkv_proj",
        value_columns=_phi3_value_columns,
    ),
    GPT2LMHeadModel: Architecture(
        lambda m: list(m.transformer.h),
        LayerPartNames("attn", "mlp", mlp_norm="ln_2"),
        value_projection="attn.c_attn",
        value_columns=_gpt2_value_columns,
    ),
    GPTNeoXForCausalLM: Architecture(
        lambda m: list(m.gpt_neox.layers), value_projection=None
    ),
}


def architecture_of(model: nn.Module) -> Architecture:
    """Looks up the model's architecture."""
    for cls in type(model).__mro__:
        if cls in ARCHITECTURE_REGISTRY:
            return ARCHITECTURE_REGISTRY[cls]
    raise ValueError(f"{type(model).__name__!r} is not registered.")


def layer_part_names(model: nn.Module) -> LayerPartNames:
    """Names of one decoder layer's sub-modules."""
    parts = architecture_of(model).parts
    if parts is None:
        raise ValueError(f"{type(model).__name__!r}: layer parts are not registered.")

    return parts


def value_projection(model: nn.Module, layer: nn.Module) -> nn.Module:
    """Decoder layer's value projection, possibly fused with queries and keys."""
    name = architecture_of(model).value_projection
    if name is None:
        raise ValueError(
            f"{type(model).__name__!r}: value projection is not registered."
        )

    return layer.get_submodule(name)


def value_columns(model: PreTrainedModel) -> slice:
    """Output features of the value projection that hold the values."""
    return architecture_of(model).value_columns(model.config)


def residual_multiplier(model: PreTrainedModel) -> float:
    """Scale on sublayer's output before the residual."""
    return architecture_of(model).residual_multiplier(model.config)


def context_length(model: nn.Module) -> Optional[int]:
    """The longest input the model has positions for."""
    config = getattr(model, "config", None)
    return getattr(config, "max_position_embeddings", None)


def vocabulary_size(model: nn.Module) -> Optional[int]:
    """The number of tokens the model has an embedding for.

    Read from the embedding matrix, since nested configs (e.g. multimodal) have no top-level vocab_size.
    """
    get_embeddings = getattr(model, "get_input_embeddings", None)
    try:
        weight = getattr(get_embeddings(), "weight", None) if get_embeddings else None
    except NotImplementedError:
        weight = None

    if isinstance(weight, torch.Tensor):
        return weight.shape[0]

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
