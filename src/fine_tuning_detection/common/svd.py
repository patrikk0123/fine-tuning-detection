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

            # clamp garbage values to a floor relative to the largest singular value
            singular_values = np.maximum(singular_values, singular_values[0] * 1e-12)

            log_ratios = np.log(singular_values[:-1] / (singular_values[1:] + 1e-30))
            # min_rank skips the leading drops
            searchable = log_ratios[min_rank - 1 :]
            if searchable.size == 0:
                continue

            peak_idx = int(np.argmax(searchable)) + min_rank - 1
            rank_list.append(peak_idx + 1)
            peak_ratios.append(float(log_ratios[peak_idx]))

        except RuntimeError as e:
            logger.debug(f"SVD failed: {e}")
            rank_list.append(min_rank)
            peak_ratios.append(0.0)

    if not rank_list:
        logger.warning("All rows are zero.")
        return min_rank, 0.0

    return min(rank_list), max(peak_ratios)
