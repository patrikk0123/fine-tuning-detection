import random

import pytest

from fine_tuning_detection.model_provenance import compute_agreement, decide_provenance

ALPHA = 0.05


def _stream(rng: random.Random, n: int, vocab: int = 200) -> list[str]:
    return [str(rng.randrange(vocab)) for _ in range(n)]


def _agreeing_stream(
    rng: random.Random, reference: list[str], p: float, vocab: int = 200
) -> list[str]:
    """A stream agreeing with reference on each position with probability p."""
    return [
        token if rng.random() < p else str(rng.randrange(vocab, 2 * vocab))
        for token in reference
    ]


def test_agreement_of_identical_streams_is_one(rng: random.Random) -> None:
    tokens = _stream(rng, 100)
    assert compute_agreement(tokens, tokens) == (1.0, 100)


def test_agreement_of_disjoint_streams_is_zero() -> None:
    assert compute_agreement(["a", "b"], ["c", "d"]) == (0.0, 0)


def test_empty_outputs_never_agree() -> None:
    assert compute_agreement(["", "a", ""], ["", "a", "b"]) == (1 / 3, 1)


def test_child_identical_to_base_is_derived(rng: random.Random) -> None:
    child = _stream(rng, 400)
    controls = {f"control_{i}": _stream(rng, 400) for i in range(3)}

    result = decide_provenance(child, child, controls, ALPHA)

    assert result.is_base
    assert result.base_agreement == 1.0
    assert all(result.rejected.values())


def test_no_controls_is_not_derived(rng: random.Random) -> None:
    child = _stream(rng, 100)

    result = decide_provenance(child, child, {}, ALPHA)

    assert not result.is_base


def test_control_closer_than_base_is_not_derived(rng: random.Random) -> None:
    child = _stream(rng, 400)
    base = _agreeing_stream(rng, child, 0.3)
    controls = {
        "close_control": _agreeing_stream(rng, child, 0.8),
        "far_control": _agreeing_stream(rng, child, 0.1),
    }

    result = decide_provenance(child, base, controls, ALPHA)

    assert not result.is_base
    assert not result.rejected["close_control"]


def test_one_unbeaten_control_is_not_derived(rng: random.Random) -> None:
    child = _stream(rng, 400)
    base = _agreeing_stream(rng, child, 0.6)
    controls = {
        "weak": _agreeing_stream(rng, child, 0.1),
        "similar": _agreeing_stream(rng, child, 0.6),
    }

    result = decide_provenance(child, base, controls, ALPHA)

    assert not result.is_base


def test_false_positive_rate_below_alpha() -> None:
    rng = random.Random(11)
    trials, n, p = 600, 400, 0.45

    false_positives = 0
    for _ in range(trials):
        child = _stream(rng, n)
        base = _agreeing_stream(rng, child, p)
        controls = {f"control_{i}": _agreeing_stream(rng, child, p) for i in range(3)}
        if decide_provenance(child, base, controls, ALPHA).is_base:
            false_positives += 1

    observed = false_positives / trials
    assert observed <= ALPHA + 0.02, (
        f"False positive rate {observed:.3f} exceeds alpha {ALPHA}"
    )


def test_false_negative_rate_is_low() -> None:
    rng = random.Random(12)
    trials, n = 200, 400

    detected = 0
    for _ in range(trials):
        child = _stream(rng, n)
        base = _agreeing_stream(rng, child, 0.8)
        controls = {f"control_{i}": _agreeing_stream(rng, child, 0.2) for i in range(3)}
        if decide_provenance(child, base, controls, ALPHA).is_base:
            detected += 1

    assert detected / trials > 0.95


@pytest.mark.parametrize("num_controls", [1, 3, 8])
def test_result_reports_every_control(rng: random.Random, num_controls: int) -> None:
    child = _stream(rng, 200)
    base = _agreeing_stream(rng, child, 0.7)
    controls = {f"control_{i}": _stream(rng, 200) for i in range(num_controls)}

    result = decide_provenance(child, base, controls, ALPHA)

    assert set(result.control_agreements) == set(controls)
    assert set(result.p_values) == set(controls)
    assert set(result.rejected) == set(controls)
