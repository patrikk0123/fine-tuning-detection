from dataclasses import dataclass
from types import TracebackType
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle
from transformers import (
    GPT2LMHeadModel,
    LlamaForCausalLM,
    MistralForCausalLM,
    Qwen2ForCausalLM,
)

from fine_tuning_detection.common import LayerOutput

type LayerPartNames = tuple[str, str, str]
type ForwardPreHook = Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], None]
type ForwardHook = Callable[[nn.Module, tuple[Any, ...], LayerOutput], None]


@dataclass(frozen=True)
class DecoderLayerParts:
    self_attn: nn.Module
    post_attention_norm: nn.Module
    mlp: nn.Module


DECODER_LAYER_PARTS_REGISTRY: dict[type, LayerPartNames] = {
    LlamaForCausalLM: ("self_attn", "post_attention_layernorm", "mlp"),
    MistralForCausalLM: ("self_attn", "post_attention_layernorm", "mlp"),
    Qwen2ForCausalLM: ("self_attn", "post_attention_layernorm", "mlp"),
    GPT2LMHeadModel: ("attn", "ln_2", "mlp"),
}


def get_decoder_layer_parts(model: nn.Module, layer: nn.Module) -> DecoderLayerParts:
    """Resolve the attention, post-attention norm and MLP of one decoder layer."""
    for cls in type(model).__mro__:
        names = DECODER_LAYER_PARTS_REGISTRY.get(cls)
        if names is not None:
            return DecoderLayerParts(*(layer.get_submodule(name) for name in names))

    # supports pre-norm decoder layers with a sequential attention/MLP
    raise ValueError(f"{type(model).__name__!r} is not registered")


def hidden_state_of(output: LayerOutput) -> torch.Tensor:
    return output[0] if isinstance(output, (tuple, list)) else output


@dataclass(frozen=True)
class LayerCall:
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    @property
    def hidden_states(self) -> torch.Tensor:
        """Return the hidden state a recorded layer call was made with."""
        hidden_states = self.args[0] if self.args else self.kwargs.get("hidden_states")
        if hidden_states is None:
            raise ValueError("Recorded decoder layer call carries no hidden state.")
        return hidden_states

    def replay(self, layer: nn.Module) -> torch.Tensor:
        """Call `layer` with these arguments and return its hidden state."""
        return hidden_state_of(layer(*self.args, **self.kwargs))


class DecoderLayerRecorder:
    """Records what every decoder layer received and its attention sublayer output.

    Parameters
    ----------
    model : nn.Module
        The model the layers belong to.
    layers : dict[int, nn.Module]
        The decoder layers to hook.

    Attributes
    ----------
    layers : dict[int, nn.Module]
        The hooked layers, keyed by layer index.
    parts : dict[int, DecoderLayerParts]
        Each hooked layer's sub-modules, keyed by layer index.
    calls : dict[int, LayerCall]
        Positional and keyword arguments each layer was called with, ready to
        be replayed against the candidate model's matching layer.
    attention_outputs : dict[int, torch.Tensor]
        Output of each layer's self-attention module.
    """

    layers: dict[int, nn.Module]
    parts: dict[int, DecoderLayerParts]
    calls: dict[int, LayerCall]
    attention_outputs: dict[int, torch.Tensor]

    def __init__(self, model: nn.Module, layers: dict[int, nn.Module]) -> None:
        self.layers = layers
        self.parts = {
            index: get_decoder_layer_parts(model, layer)
            for index, layer in layers.items()
        }
        self.calls = {}
        self.attention_outputs = {}
        self._handles: list[RemovableHandle] = []

    def _call_hook(self, index: int) -> ForwardPreHook:
        def hook(
            _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> None:
            self.calls[index] = LayerCall(args, dict(kwargs))

        return hook

    def _attention_hook(self, index: int) -> ForwardHook:
        def hook(
            _module: nn.Module, _args: tuple[Any, ...], output: LayerOutput
        ) -> None:
            self.attention_outputs[index] = hidden_state_of(output).detach()

        return hook

    def __enter__(self) -> "DecoderLayerRecorder":
        for index, parts in self.parts.items():
            self._handles.append(
                self.layers[index].register_forward_pre_hook(
                    self._call_hook(index), with_kwargs=True
                )
            )
            self._handles.append(
                parts.self_attn.register_forward_hook(self._attention_hook(index))
            )

        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
