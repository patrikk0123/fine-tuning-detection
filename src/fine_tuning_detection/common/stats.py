import math

from scipy.stats import fisher_exact, norm


def compare_proportions_ztest(
    hits_a: int, hits_b: int, n: int, small_count_threshold: int = 5
) -> float:
    """One-sided z-test H_0: p_a <= p_b, H_1: p_a > p_b.
    Falls back to Fisher's exact test for small cell counts.

    Parameters
    ----------
    hits_a : int
        Number of successes in group A.
    hits_b : int
        Number of successes in group B.
    n : int
        Number of trials (same for both groups).
    small_count_threshold : int, optional
        Minimum count below which Fisher's exact test is used, by default 5.

    Returns
    -------
    float
        Right-tail p-value. Small values indicate p_a is significantly greater than p_b.
    """
    if min(hits_a, hits_b, n - hits_a, n - hits_b) < small_count_threshold:
        contingency = [[hits_a, hits_b], [n - hits_a, n - hits_b]]
        _, p_value = fisher_exact(contingency, alternative="greater")
        return float(p_value)

    p_pooled = (hits_a + hits_b) / (2 * n)
    if p_pooled in (0.0, 1.0):
        return 1.0

    se = math.sqrt(p_pooled * (1 - p_pooled) * 2 / n)
    if se < 1e-10:
        return 1.0

    z = (hits_a / n - hits_b / n) / se
    return float(1 - norm.cdf(z))


def holm_bonferroni(p_values: list[float], alpha: float) -> list[bool]:
    """Holm-Bonferroni correction for multiple hypothesis testing.

    Parameters
    ----------
    p_values : list[float]
        P-value for each hypothesis.
    alpha : float
        Significance level.

    Returns
    -------
    list[bool]
        List of rejection decisions (True = reject H_0).
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    rejected = [False] * m

    for rank, idx in enumerate(order):
        if p_values[idx] <= alpha / (m - rank):
            rejected[idx] = True
        else:
            break

    return rejected
