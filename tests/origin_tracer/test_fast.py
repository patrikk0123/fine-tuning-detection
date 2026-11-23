import copy
import dataclasses

import pytest
import torch

from fine_tuning_detection.common import InMemoryModel, TransformersModel
from fine_tuning_detection.common.models.obfuscation import (
    permute_attention,
    permute_mlp,
    scale_attention,
)
from fine_tuning_detection.origin_tracer import (
    FastOriginTracer,
    OriginTracerConfig,
)
from tests.fixtures.models import (
    HIDDEN_SIZE,
    ModelPair,
    add_massive_activations,
    apply_full_finetune,
    apply_lora,
    build_base_model,
)
from tests.fixtures.real_models import TRUE_RANK
from tests.fixtures.tokenizer import FakeTokenizer


def _config(**overrides: object) -> OriginTracerConfig:
    defaults = OriginTracerConfig(num_cycles=30, num_tokens=HIDDEN_SIZE)
    return dataclasses.replace(defaults, **overrides)


def _tracer(
    base: torch.nn.Module,
    child: torch.nn.Module,
    tokenizer: FakeTokenizer,
    **overrides: object,
) -> FastOriginTracer:
    return FastOriginTracer(
        InMemoryModel("child", child, tokenizer),
        InMemoryModel("base", base, tokenizer),
        _config(**overrides),
    )


def _estimate(
    base: torch.nn.Module,
    child: torch.nn.Module,
    tokenizer: FakeTokenizer,
    **overrides: object,
) -> int:
    return _tracer(base, child, tokenizer, **overrides).run().estimated_rank


@pytest.mark.parametrize("rank", [2, 4, 8, 16])
def test_recovers_the_injected_lora_rank(rank: int, tokenizer: FakeTokenizer) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank)

    assert _estimate(base, child, tokenizer) == rank


@pytest.mark.parametrize("rank", [4, 8])
def test_recovers_the_rank_under_massive_activations(
    rank: int, tokenizer: FakeTokenizer
) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank)
    add_massive_activations(base)
    add_massive_activations(child)

    assert _estimate(base, child, tokenizer) == rank


def test_is_defeated_by_attention_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    permute_attention(child)

    assert _estimate(model_pair.base, child, tokenizer) != model_pair.rank


def test_is_defeated_by_scaling_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    scale_attention(child)

    assert _estimate(model_pair.base, child, tokenizer) != model_pair.rank


def test_survives_mlp_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    """The MLP is after v_proj, so rewriting it cannot reach the comparison."""
    child = copy.deepcopy(model_pair.child)
    permute_mlp(child)

    assert _estimate(model_pair.base, child, tokenizer) == model_pair.rank


def test_identical_models_give_a_weaker_peak_than_a_lora(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    unchanged = _tracer(
        model_pair.base, copy.deepcopy(model_pair.base), tokenizer
    ).run()
    fine_tuned = _tracer(model_pair.base, model_pair.child, tokenizer).run()

    assert max(unchanged.layer_peaks.values()) < max(fine_tuned.layer_peaks.values())


def test_is_deterministic_for_a_fixed_seed(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    first = _estimate(model_pair.base, model_pair.child, tokenizer)
    second = _estimate(model_pair.base, model_pair.child, tokenizer)

    assert first == second


def test_batch_size_does_not_change_the_ranks(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    one = _tracer(model_pair.base, model_pair.child, tokenizer, batch_size=1).run()
    many = _tracer(model_pair.base, model_pair.child, tokenizer, batch_size=24).run()

    assert one.layer_ranks == many.layer_ranks


@pytest.mark.slow
@pytest.mark.real_models
def test_recovers_the_rank_of_a_real_lora(
    real_lora: InMemoryModel, real_base: TransformersModel
) -> None:
    result = FastOriginTracer(real_lora, real_base, OriginTracerConfig()).run()

    assert result.estimated_rank == TRUE_RANK


@pytest.mark.parametrize("target", ["self_attn.q_proj", "self_attn.k_proj"])
def test_a_lora_on_query_or_key_leaves_no_trace(
    target: str, tokenizer: FakeTokenizer
) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank=8, target=target)

    result = _tracer(base, child, tokenizer).run()

    assert max(result.layer_peaks.values()) == 0.0


def test_a_lora_on_the_mlp_leaves_no_trace(tokenizer: FakeTokenizer) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank=8, target="mlp.up_proj")

    result = _tracer(base, child, tokenizer).run()

    assert max(result.layer_peaks.values()) == 0.0


def test_a_full_fine_tune_gives_a_weaker_signal_than_a_lora(
    tokenizer: FakeTokenizer,
) -> None:
    base = build_base_model()

    fine_tuned = copy.deepcopy(base)
    apply_full_finetune(fine_tuned)

    low_rank = copy.deepcopy(base)
    apply_lora(low_rank, rank=8)

    full = _tracer(base, fine_tuned, tokenizer).run()
    lora = _tracer(base, low_rank, tokenizer).run()

    assert max(full.layer_peaks.values()) < max(lora.layer_peaks.values()) / 10
