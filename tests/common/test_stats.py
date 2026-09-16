import pytest

from fine_tuning_detection.common import compare_proportions_ztest, holm_bonferroni


def test_ztest_equal_proportions_is_half() -> None:
    assert compare_proportions_ztest(400, 400, 1000) == pytest.approx(0.5)


def test_ztest_bigger_difference_gives_smaller_p() -> None:
    p_values: list[int | float] = [
        compare_proportions_ztest(hits, 500, 1000) for hits in range(500, 900, 50)
    ]
    assert p_values == sorted(p_values, reverse=True)


def test_holm_bonferroni_never_rejects_more_than_uncorrected() -> None:
    """The correction may only ever withdraw rejections, never add them."""
    alpha = 0.05
    p_values = [0.001, 0.02, 0.03, 0.049]
    corrected = holm_bonferroni(p_values, alpha)
    for corrected_flag, p in zip(corrected, p_values):
        if corrected_flag:
            assert p <= alpha
