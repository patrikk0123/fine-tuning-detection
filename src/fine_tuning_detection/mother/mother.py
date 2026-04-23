import numpy as np
import torch
from scipy.stats import kurtosis as scipy_kurtosis


class Mother:
    @staticmethod
    def weight_kurtosis(param: torch.Tensor) -> float:
        """Excess kurtosis of a flattened weight tensor."""
        return float(
            scipy_kurtosis(param.detach().float().cpu().flatten().numpy(), fisher=True)
        )

    @staticmethod
    def model_kurtosis(
        layers_params: list[list[tuple[str, torch.Tensor]]],
    ) -> float:
        total = 0.0
        for layer_params in layers_params:
            for _, param in layer_params:
                total += Mother.weight_kurtosis(param)

        return total

    @staticmethod
    def weight_l2_distance(u: torch.Tensor, v: torch.Tensor) -> float:
        diff = u.detach().float() - v.detach().float()
        return float(diff.pow(2).mean().sqrt())

    @staticmethod
    def layer_l2_distance(
        model_a_params: list[tuple[str, torch.Tensor]],
        model_b_params: list[tuple[str, torch.Tensor]],
    ) -> float:
        model_b_dict = dict(model_b_params)
        distances = [
            Mother.weight_l2_distance(params, model_b_dict[name])
            for name, params in model_a_params
        ]

        return float(np.mean(distances))

    @staticmethod
    def layer_rank_distance(
        model_a_params: list[tuple[str, torch.Tensor]],
        model_b_params: list[tuple[str, torch.Tensor]],
    ) -> float:
        model_b_dict = dict(model_b_params)
        total_rank = 0

        for name, params in model_a_params:
            diff = params.detach().float() - model_b_dict[name].detach().float()
            if diff.dim() < 2:
                diff = diff.unsqueeze(0)
            total_rank += int(torch.linalg.matrix_rank(diff))

        return float(total_rank)
