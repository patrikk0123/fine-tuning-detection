import numpy as np
import torch


# based on: https://github.com/jayroxis/CKA-similarity/blob/a0d139ede80766d5f680177c098a12e28d53f06a/CKA.py
class Cka:
    def __init__(self) -> None:
        pass

    def centering(self, K: torch.Tensor) -> torch.Tensor:
        n = K.shape[0]
        unit = torch.ones(n, n, dtype=K.dtype, device=K.device)
        I = torch.eye(n, dtype=K.dtype, device=K.device)
        H = I - unit / n
        return H @ K @ H

    def linear_HSIC(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        L_X = X @ X.T
        L_Y = Y @ Y.T
        return torch.sum(self.centering(L_X) * self.centering(L_Y))

    def linear_CKA(self, X: torch.Tensor, Y: torch.Tensor) -> float:
        X = X.float()
        Y = Y.float()

        hsic = self.linear_HSIC(X, Y)
        var1 = np.sqrt(self.linear_HSIC(X, X))
        var2 = np.sqrt(self.linear_HSIC(Y, Y))

        return float((hsic / (var1 * var2)).cpu())
