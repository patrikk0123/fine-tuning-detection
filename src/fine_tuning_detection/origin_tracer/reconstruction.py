import logging
from typing import Callable, Optional

import torch
import torch.nn as nn

from fine_tuning_detection.common import at_least_float32_module

from .layers import DecoderLayerParts

logger = logging.getLogger(__name__)

type ResidualMLP = Callable[[torch.Tensor], torch.Tensor]

_CONVERGENCE_CHECK_INTERVAL = 25


def _at_least_float32_or_identity(module: Optional[nn.Module]) -> nn.Module:
    return at_least_float32_module(module) if module is not None else nn.Identity()


def residual_mlp(parts: DecoderLayerParts) -> ResidualMLP:
    """Build the base model's residual MLP as a float32 function of y.

    Parameters
    ----------
    parts : DecoderLayerParts
        Sub-modules of the base model's decoder layer.

    Returns
    -------
    ResidualMLP
        y + residual_multiplier * mlp_output_norm(mlp(mlp_norm(y)))
    """
    mlp_norm = _at_least_float32_or_identity(parts.mlp_norm)
    mlp = at_least_float32_module(parts.mlp)
    mlp_output_norm = _at_least_float32_or_identity(parts.mlp_output_norm)
    multiplier = parts.residual_multiplier

    def forward(y: torch.Tensor) -> torch.Tensor:
        return y + multiplier * mlp_output_norm(mlp(mlp_norm(y)))

    return forward


def reconstruct_intermediate_states(
    forward: ResidualMLP,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    tolerance: float,
    initial: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the residual MLP.

    Parameters
    ----------
    forward : ResidualMLP
        The base model's residual MLP for this layer.
    targets : torch.Tensor
        Observed child layer outputs, shape [num_tokens, hidden].
    steps : int
        Maximum gradient-descent steps.
    lr : float
        Learning rate.
    tolerance : float
        Stop once every row's relative residual is below this.
    initial : Optional[torch.Tensor]
        Where the search starts, shape of targets. None starts from the targets.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Reconstructed intermediate states.
    """
    if targets.dtype.itemsize < torch.float32.itemsize:
        targets = targets.float()
    target_norms = targets.norm(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)

    start = targets if initial is None else initial.to(targets.dtype)
    y = start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([y], lr=lr)

    best = y.detach().clone()
    best_residual = torch.full_like(target_norms, torch.inf)

    for step in range(steps):
        residual = forward(y) - targets
        y.grad = torch.autograd.grad(residual.pow(2).sum(), y)[0]

        if step % _CONVERGENCE_CHECK_INTERVAL == 0:
            with torch.no_grad():
                relative = residual.norm(dim=-1) / target_norms
                improved = relative < best_residual
                best_residual = torch.where(improved, relative, best_residual)
                best[improved] = y.detach()[improved]

            if float(best_residual.max()) < tolerance:
                logger.debug(f"MLP inversion converged after {step + 1} steps.")
                break

        optimizer.step()

    return best, best_residual
