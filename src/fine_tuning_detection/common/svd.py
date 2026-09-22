import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


"""
    Estimate the rank of a stack of difference vectors by random sub-sampling
    and SVD.

    For each cycle:
      1. Sample n_select rows at random
      2. Stack into matrix M of shape [n_select, d]
      3. Compute singular values gamma_1 >= ... >= gamma_n
      4. Rank estimate = argmax_i log(gamma_i / gamma_{i+1}) + 1

    Parameters
    ----------
    rows       : list of 1-D tensors, each the difference vector for one token
    n_select   : number of rows to sample per cycle
    num_cycles : number of random sampling cycles
    min_rank   : smallest rank the argmax may return

    Returns
    -------
    (rank, peak_log_ratio)
      rank           – estimated rank (min over cycles)
      peak_log_ratio – maximum log-ratio seen across all cycles
    """


def rank_from_matrix(
    rows: list[torch.Tensor],
    n_select: int,
    num_cycles: int,
    min_rank: int = 1,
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
            # identical models leave no difference to decompose
            if not singular_values.size or singular_values[0] == 0:
                continue

            # clamp garbage values to a floor relative to the largest singular
            # value; dropping them would also drop the cliff into them, and a
            # fixed value would depend on the matrix scale and
            # could discard a whole small-magnitude difference
            singular_values = np.maximum(singular_values, singular_values[0] * 1e-12)

            log_ratios = np.log(singular_values[:-1] / (singular_values[1:] + 1e-30))
            # min_rank skips the leading drops
            searchable = log_ratios[min_rank - 1 :]

            if searchable.size == 0:
                # rank_list.append(min_rank)
                # peak_ratios.append(0.0)
                continue

            peak_idx = int(np.argmax(searchable)) + min_rank - 1
            rank_list.append(peak_idx + 1)
            peak_ratios.append(float(log_ratios[peak_idx]))

        except RuntimeError as e:
            logger.debug(f"SVD failed: {e}")
            rank_list.append(min_rank)
            peak_ratios.append(0.0)

    rank = min(rank_list) if rank_list else min_rank
    peak = max(peak_ratios) if peak_ratios else 0.0

    return rank, peak
