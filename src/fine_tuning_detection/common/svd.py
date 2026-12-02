import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def rank_from_matrix(
    rows: list[torch.Tensor],
    n_select: int,
    num_cycles: int,
    min_rank: int = 1,
) -> tuple[int, float]:
    # (rank, peak) per cycle
    cycles: list[tuple[int, float]] = []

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
            # the SVD sometimes returns NaN
            if not np.isfinite(singular_values).all():
                logger.debug("SVD returned non-finite singular values.")
                continue

            # clamp garbage values to a floor relative to the largest singular value
            singular_values = np.maximum(singular_values, singular_values[0] * 1e-12)

            log_ratios = np.log(singular_values[:-1] / (singular_values[1:] + 1e-30))
            # min_rank skips the leading drops
            searchable = log_ratios[min_rank - 1 :]
            if searchable.size == 0:
                continue

            peak_idx = int(np.argmax(searchable)) + min_rank - 1
            cycles.append((peak_idx + 1, float(log_ratios[peak_idx])))

        # a failed cycle must not decide the rank
        except RuntimeError as e:
            logger.debug(f"SVD failed: {e}")
            continue

    if not cycles:
        logger.warning("All rows are zero or every SVD failed.")
        return min_rank, 0.0

    rank = min(cycle_rank for cycle_rank, _ in cycles)
    peak = max(cycle_peak for cycle_rank, cycle_peak in cycles if cycle_rank == rank)
    return rank, peak
