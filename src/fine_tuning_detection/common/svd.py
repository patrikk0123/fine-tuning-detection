"""
SVD-based rank estimation shared across all detection methods.
"""

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


"""
    Estimate the rank of the subspace spanned by a list of difference vectors
    using random sub-sampling and SVD (Algorithm 1, Lines 9-15 of
    arXiv:2505.19466).

    For each cycle:
      1. Sample n_select rows at random
      2. Stack into matrix M of shape [n_select, d]
      3. Compute singular values gamma_1 >= ... >= gamma_n
      4. Rank estimate = argmax_i log(gamma_i / gamma_{i+1}) + 1

    Final rank = min over all cycles (paper's Theorem 2 justification:
    with enough cycles, at least one will contain only well-reconstructed
    rows, giving the true rank; all others give >= true rank).

    Parameters
    ----------
    rows       : list of 1-D tensors, each the difference vector for one token
    n_select   : number of rows to sample per cycle (n = h/2 in the paper)
    num_cycles : number of random sampling cycles (t in the paper)

    Returns
    -------
    (rank, peak_log_ratio)
      rank           – estimated rank (min over cycles)
      peak_log_ratio – maximum log-ratio seen across all cycles (proxy for
                       signal strength; used to rank layers in §5.3)
    """


def rank_from_matrix(
    rows: list[torch.Tensor],
    n_select: int,
    num_cycles: int,
) -> tuple[int, float]:
    rank_list: list[int] = []
    peak_ratios: list[float] = []

    n = min(n_select, len(rows))

    for _ in range(num_cycles):
        row_indices = random.sample(range(len(rows)), n)
        matrix = torch.stack([rows[j] for j in row_indices], dim=0)

        try:
            singular_values = torch.linalg.svd(matrix, full_matrices=False).S
            singular_values = singular_values.cpu().float().numpy()
            singular_values = singular_values[singular_values > 1e-10]

            if len(singular_values) < 2:
                rank_list.append(1)
                peak_ratios.append(0.0)
                continue

            log_ratios = np.log(singular_values[:-1] / (singular_values[1:] + 1e-30))
            peak_idx = int(np.argmax(log_ratios))
            rank_list.append(peak_idx + 1)
            peak_ratios.append(float(log_ratios[peak_idx]))

        except RuntimeError as e:
            logger.debug(f"SVD failed: {e}")
            rank_list.append(1)
            peak_ratios.append(0.0)

    rank = min(rank_list) if rank_list else 1
    peak = max(peak_ratios) if peak_ratios else 0.0

    return rank, peak
