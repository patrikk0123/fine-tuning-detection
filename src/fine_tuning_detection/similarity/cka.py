import torch

from fine_tuning_detection.common import at_least_float32_tensor


# based on: https://github.com/jayroxis/CKA-similarity/blob/a0d139ede80766d5f680177c098a12e28d53f06a/CKA.py
def centering(gram: torch.Tensor) -> torch.Tensor:
    n = gram.shape[0]
    unit = torch.ones(n, n, dtype=gram.dtype, device=gram.device)
    identity = torch.eye(n, dtype=gram.dtype, device=gram.device)
    centerer = identity - unit / n
    return centerer @ gram @ centerer


def linear_hsic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sum(centering(x @ x.T) * centering(y @ y.T))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = at_least_float32_tensor(x)
    y = at_least_float32_tensor(y)

    hsic = linear_hsic(x, y)
    norm_x = torch.sqrt(linear_hsic(x, x))
    norm_y = torch.sqrt(linear_hsic(y, y))

    return float(hsic / (norm_x * norm_y))
