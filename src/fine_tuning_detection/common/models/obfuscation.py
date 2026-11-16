from enum import Enum
from typing import Callable, Iterable, NamedTuple

import torch
from torch import nn
from transformers import PreTrainedModel

from .architecture import get_layers


class _HeadLayout(NamedTuple):
    num_heads: int
    num_kv_heads: int
    head_dim: int

    @property
    def group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    def query_heads_of(self, kv_head: int) -> torch.Tensor:
        start = kv_head * self.group_size
        return torch.arange(start, start + self.group_size)


def _head_layout(model: PreTrainedModel) -> _HeadLayout:
    config = model.config
    num_heads = config.num_attention_heads
    num_kv_heads = getattr(config, "num_key_value_heads", None) or num_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // num_heads
    return _HeadLayout(num_heads, num_kv_heads, head_dim)


def _linear(layer: nn.Module, name: str) -> nn.Linear:
    module = layer.get_submodule(name)
    if not isinstance(module, nn.Linear):
        raise AttributeError(f"{name!r} is not a Linear")
    return module


def _scale_factors(
    n: int, spread: float, generator: torch.Generator, weight: torch.Tensor
) -> torch.Tensor:
    exponent = torch.rand(n, generator=generator, dtype=weight.dtype) * 2 - 1
    return (spread**exponent).to(weight.device)


def permute_attention(model: PreTrainedModel, seed: int = 1) -> None:
    """Shuffle the value dimensions and the query heads."""
    layout = _head_layout(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in get_layers(model):
            q = _linear(layer, "self_attn.q_proj")
            v = _linear(layer, "self_attn.v_proj")
            o = _linear(layer, "self_attn.o_proj")

            v_rows = torch.arange(v.out_features)
            o_cols = torch.arange(o.in_features)
            for kv_head in range(layout.num_kv_heads):
                inner = torch.randperm(layout.head_dim, generator=generator)
                v_rows[kv_head * layout.head_dim : (kv_head + 1) * layout.head_dim] = (
                    inner + kv_head * layout.head_dim
                )
                for head in layout.query_heads_of(kv_head).tolist():
                    o_cols[head * layout.head_dim : (head + 1) * layout.head_dim] = (
                        inner + head * layout.head_dim
                    )
            v.weight.copy_(v.weight[v_rows, :])
            if v.bias is not None:
                v.bias.copy_(v.bias[v_rows])
            o.weight.copy_(o.weight[:, o_cols])

            heads = torch.arange(layout.num_heads)
            for kv_head in range(layout.num_kv_heads):
                group = layout.query_heads_of(kv_head)
                order = torch.randperm(layout.group_size, generator=generator)
                heads[group] = group[order]
            blocks = (
                heads[:, None] * layout.head_dim + torch.arange(layout.head_dim)
            ).reshape(-1)
            q.weight.copy_(q.weight[blocks, :])
            o.weight.copy_(o.weight[:, blocks])
            if q.bias is not None:
                q.bias.copy_(q.bias[blocks])


def permute_mlp(model: PreTrainedModel, seed: int = 2) -> None:
    """Reorder gate_proj, up_proj and down_proj the same way, so the layer output is unchanged."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in get_layers(model):
            gate = _linear(layer, "mlp.gate_proj")
            up = _linear(layer, "mlp.up_proj")
            down = _linear(layer, "mlp.down_proj")
            permutation = torch.randperm(gate.out_features, generator=generator)
            gate.weight.copy_(gate.weight[permutation, :])
            up.weight.copy_(up.weight[permutation, :])
            down.weight.copy_(down.weight[:, permutation])


def scale_attention(model: PreTrainedModel, seed: int = 3, spread: float = 4.0) -> None:
    """Scale v_proj rows and undo it in o_proj columns."""
    layout = _head_layout(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in get_layers(model):
            v = _linear(layer, "self_attn.v_proj")
            o = _linear(layer, "self_attn.o_proj")

            factors = _scale_factors(v.out_features, spread, generator, v.weight)

            v.weight.mul_(factors[:, None])
            if v.bias is not None:
                v.bias.mul_(factors)
            per_kv = factors.reshape(layout.num_kv_heads, layout.head_dim)
            o_factors = per_kv.repeat_interleave(layout.group_size, dim=0).reshape(-1)
            o.weight.div_(o_factors[None, :])


def scale_mlp(model: PreTrainedModel, seed: int = 4, spread: float = 4.0) -> None:
    """Scale up_proj rows nad unto it in down_proj columns."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in get_layers(model):
            up = _linear(layer, "mlp.up_proj")
            down = _linear(layer, "mlp.down_proj")

            factors = _scale_factors(up.out_features, spread, generator, up.weight)

            up.weight.mul_(factors[:, None])
            down.weight.div_(factors[None, :])


class Transform(str, Enum):
    """Weight transform that keeps the model's output.

    permute_attention : shuffle the value and the query projections
    permute_mlp       : shuffle the MLP
    scale_attention   : rescale the value projection's rows
    scale_mlp         : rescale the up projection's rows
    """

    permute_attention = "permute_attention"
    permute_mlp = "permute_mlp"
    scale_attention = "scale_attention"
    scale_mlp = "scale_mlp"


TRANSFORMS: dict[Transform, Callable[..., None]] = {
    Transform.permute_attention: permute_attention,
    Transform.permute_mlp: permute_mlp,
    Transform.scale_attention: scale_attention,
    Transform.scale_mlp: scale_mlp,
}


def obfuscate(
    model: PreTrainedModel, transforms: Iterable[Transform], seed: int = 0
) -> None:
    """Apply the transforms in an order."""
    selected = set(transforms)
    for i, transform in enumerate(t for t in Transform if t in selected):
        TRANSFORMS[transform](model, seed=seed + i)
