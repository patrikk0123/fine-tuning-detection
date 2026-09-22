from typing import Any, Callable, Optional

import torch
from torch import nn

LayerOutput = torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]

type ActivationExtractor = Callable[[LayerOutput, Optional[torch.Tensor]], torch.Tensor]

type ForwardPreHook = Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], None]
type ForwardHook = Callable[[nn.Module, tuple[Any, ...], LayerOutput], None]


def default_activation_extractor(
    output: LayerOutput,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    hidden_state = output[0] if isinstance(output, (tuple, list)) else output
    if hidden_state.dim() == 3:  # [B, seq, hidden]
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float().to(hidden_state.device)
            summed = (hidden_state.float() * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            return (summed / counts).cpu()  # [B, hidden]
        return hidden_state.float().mean(dim=1).cpu()
    if hidden_state.dim() == 4:  # [B, C, H, W]
        return hidden_state.float().mean(dim=(2, 3)).cpu()
    return hidden_state.float().flatten(start_dim=1).cpu()
