import numpy as np
import torch
from scipy.stats import kurtosis as scipy_kurtosis

from fine_tuning_detection.common import at_least_float32_tensor


def weight_kurtosis(param: torch.Tensor) -> float:
    """Excess kurtosis of a flattened weight tensor."""
    return float(
        scipy_kurtosis(
            at_least_float32_tensor(param.detach()).cpu().flatten().numpy(), fisher=True
        )
    )


def model_kurtosis(
    layers_params: list[list[tuple[str, torch.Tensor]]],
) -> float:
    total = 0.0
    for layer_params in layers_params:
        for _, param in layer_params:
            total += weight_kurtosis(param)

    return total


def weight_l2_distance(u: torch.Tensor, v: torch.Tensor) -> float:
    diff = at_least_float32_tensor(u.detach()) - at_least_float32_tensor(v.detach())
    return float(diff.pow(2).mean().sqrt())


def layer_l2_distance(
    model_a_params: list[tuple[str, torch.Tensor]],
    model_b_params: list[tuple[str, torch.Tensor]],
) -> float:
    model_b_dict = dict(model_b_params)
    distances = [
        weight_l2_distance(params, model_b_dict[name])
        for name, params in model_a_params
    ]

    return float(np.mean(distances))


def layer_rank_distance(
    model_a_params: list[tuple[str, torch.Tensor]],
    model_b_params: list[tuple[str, torch.Tensor]],
) -> float:
    model_b_dict = dict(model_b_params)
    total_rank = 0

    for name, params in model_a_params:
        diff = at_least_float32_tensor(params.detach()) - at_least_float32_tensor(
            model_b_dict[name].detach()
        )
        if diff.dim() < 2:
            diff = diff.unsqueeze(0)
        total_rank += int(torch.linalg.matrix_rank(diff))

    return float(total_rank)
