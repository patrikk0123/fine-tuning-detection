from fine_tuning_detection.common import compare_proportions_ztest, holm_bonferroni

from .result import (
    BASE,
    CHILD,
    ControlScores,
    ControlTokens,
    ModelProvenanceResult,
    ModelScores,
)


def compute_agreement(tokens_a: list[str], tokens_b: list[str]) -> tuple[float, int]:
    """Fraction and count of prompts on which two models output the same first token.

    Empty outputs do not count as a match.

    Parameters
    ----------
    tokens_a : list[str]
        First tokens of the first model, one per prompt.
    tokens_b : list[str]
        First tokens of the second model, one per prompt.

    Returns
    -------
    tuple[float, int]
        Tuple of (agreement, hit count).
    """
    hits: int = sum(bool(a) and a == b for a, b in zip(tokens_a, tokens_b))
    return hits / len(tokens_a), hits


def decide_provenance(
    child_tokens: list[str],
    base_tokens: list[str],
    control_tokens: ControlTokens,
    alpha: float,
) -> ModelProvenanceResult:
    """Decide provenance from computed first tokens.

    Parameters
    ----------
    child_tokens : list[str]
        First tokens of the child model.
    base_tokens : list[str]
        First tokens of the base model.
    control_tokens : ControlTokens
        First tokens of control models.
    alpha : float
        Significance level across all control tests.

    Returns
    -------
    ModelProvenanceResult
        Verdict together with the agreements and p-values it rests on.
    """
    base_agreement, base_hits = compute_agreement(child_tokens, base_tokens)
    n = len(child_tokens)

    control_agreements: ControlScores = {}
    p_values: ControlScores = {}

    for name, tokens in control_tokens.items():
        control_agreement, control_hits = compute_agreement(child_tokens, tokens)
        control_agreements[name] = control_agreement
        p_values[name] = compare_proportions_ztest(base_hits, control_hits, n)

    rejected_list = holm_bonferroni(list(p_values.values()), alpha)
    rejected = dict(zip(p_values.keys(), rejected_list))

    distinct_tokens: ModelScores = {
        CHILD: len(set(child_tokens)),
        BASE: len(set(base_tokens)),
        **{name: len(set(tokens)) for name, tokens in control_tokens.items()},
    }

    return ModelProvenanceResult(
        bool(rejected_list) and all(rejected_list),
        base_agreement,
        control_agreements,
        p_values,
        rejected,
        n,
        distinct_tokens,
    )
