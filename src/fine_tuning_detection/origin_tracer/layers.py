from dataclasses import dataclass
from types import TracebackType
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    ForwardHook,
    ForwardPreHook,
    LayerOutput,
    layer_part_names,
    residual_multiplier,
)


@dataclass(frozen=True)
class DecoderLayerParts:
    """Sub-modules of decoder layer, see `LayerPartNames`."""

    self_attn: nn.Module
    mlp: nn.Module
    mlp_norm: Optional[nn.Module] = None
    attention_output_norm: Optional[nn.Module] = None
    mlp_output_norm: Optional[nn.Module] = None
    residual_multiplier: float = 1.0

    @property
    def attention_output(self) -> nn.Module:
        """The last module the attention sublayer's output passes through."""
        if self.attention_output_norm is not None:
            return self.attention_output_norm
        return self.self_attn


def get_decoder_layer_parts(
    model: PreTrainedModel, layer: nn.Module
) -> DecoderLayerParts:
    """Resolve the sub-modules of decoder layer."""
    names = layer_part_names(model)

    def optional(name: Optional[str]) -> Optional[nn.Module]:
        return layer.get_submodule(name) if name is not None else None

    return DecoderLayerParts(
        self_attn=layer.get_submodule(names.attention),
        mlp=layer.get_submodule(names.mlp),
        mlp_norm=optional(names.mlp_norm),
        attention_output_norm=optional(names.attention_output_norm),
        mlp_output_norm=optional(names.mlp_output_norm),
        residual_multiplier=residual_multiplier(model),
    )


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
    """Records what every decoder layer received and what its attention sublayer added.

    Parameters
    ----------
    model : PreTrainedModel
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
        What each layer's attention sublayer added to the residual.
    """

    layers: dict[int, nn.Module]
    parts: dict[int, DecoderLayerParts]
    calls: dict[int, LayerCall]
    attention_outputs: dict[int, torch.Tensor]

    def __init__(self, model: PreTrainedModel, layers: dict[int, nn.Module]) -> None:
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
        multiplier = self.parts[index].residual_multiplier

        def hook(
            _module: nn.Module, _args: tuple[Any, ...], output: LayerOutput
        ) -> None:
            self.attention_outputs[index] = (
                multiplier * hidden_state_of(output).detach()
            )

        return hook

    def __enter__(self) -> "DecoderLayerRecorder":
        for index, parts in self.parts.items():
            self._handles.append(
                self.layers[index].register_forward_pre_hook(
                    self._call_hook(index), with_kwargs=True
                )
            )
            self._handles.append(
                parts.attention_output.register_forward_hook(
                    self._attention_hook(index)
                )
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
