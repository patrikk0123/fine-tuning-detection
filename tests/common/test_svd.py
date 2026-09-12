import random

import pytest
import torch

from fine_tuning_detection.common.svd import rank_from_matrix


def _low_rank_rows(
    rank: int, num_rows: int, dim: int, noise: float, seed: int = 0
) -> list[torch.Tensor]:
    """Rows of a matrix whose rank is `rank`, with optional noise added."""
    generator = torch.Generator().manual_seed(seed)
    left = torch.randn(num_rows, rank, generator=generator)
    right = torch.randn(rank, dim, generator=generator)
    matrix = left @ right
    if noise:
        matrix = matrix + noise * torch.randn(num_rows, dim, generator=generator)
    return list(matrix)


@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16, 32])
def test_recovers_rank_of_noiseless_matrix(rank: int) -> None:
    rows = _low_rank_rows(rank, num_rows=128, dim=128, noise=0.0)

    estimated, _ = rank_from_matrix(rows, n_select=64, num_cycles=20)

    assert estimated == rank


@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16, 32])
def test_recovers_rank_under_small_noise(rank: int) -> None:
    rows = _low_rank_rows(rank, num_rows=128, dim=128, noise=1e-4)

    estimated, _ = rank_from_matrix(rows, n_select=64, num_cycles=20)

    assert estimated == rank


def test_peak_ratio_is_larger_for_a_cleaner_drop() -> None:
    clean = _low_rank_rows(8, 128, 128, noise=1e-6)
    noisy = _low_rank_rows(8, 128, 128, noise=1e-1)

    _, clean_peak = rank_from_matrix(clean, 64, 20)
    _, noisy_peak = rank_from_matrix(noisy, 64, 20)

    assert clean_peak > noisy_peak


def test_full_rank_matrix_has_no_sharp_drop() -> None:
    generator = torch.Generator().manual_seed(3)
    rows = list(torch.randn(128, 128, generator=generator))

    _, peak = rank_from_matrix(rows, 64, 20)

    assert peak < 1.0


def test_rank_is_capped_by_the_number_of_sampled_rows() -> None:
    rows = _low_rank_rows(32, num_rows=128, dim=128, noise=0.0)

    estimated, _ = rank_from_matrix(rows, n_select=16, num_cycles=10)

    assert estimated <= 16


def test_is_deterministic_for_a_fixed_seed() -> None:
    rows = _low_rank_rows(8, 128, 128, noise=1e-4)

    random.seed(0)
    first = rank_from_matrix(rows, 64, 20)
    random.seed(0)
    second = rank_from_matrix(rows, 64, 20)

    assert first == second


@pytest.mark.parametrize("scale", [1e0, 1e-2, 1e-4, 1e-6, 1e-8])
def test_rank_is_invariant_to_matrix_scale(scale: float) -> None:
    rows = [row * scale for row in _low_rank_rows(8, 128, 128, noise=0.0)]

    estimated, _ = rank_from_matrix(rows, n_select=64, num_cycles=20)

    assert estimated == 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rank_survives_reduced_precision(dtype: torch.dtype) -> None:
    rows = [row.to(dtype).float() for row in _low_rank_rows(8, 128, 128, noise=0.0)]

    estimated, _ = rank_from_matrix(rows, n_select=64, num_cycles=20)

    assert estimated == 8
