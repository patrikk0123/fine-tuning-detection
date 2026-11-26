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
    FullOriginTracer,
    OriginTracerConfig,
    ReconstructionStart,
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
    defaults = OriginTracerConfig(
        num_cycles=30,
        num_tokens=HIDDEN_SIZE,
        batch_size=16,
        recon_steps=400,
        recon_lr=0.02,
    )
    return dataclasses.replace(defaults, **overrides)


def _tracer(
    base: torch.nn.Module,
    child: torch.nn.Module,
    tokenizer: FakeTokenizer,
    **overrides: object,
) -> FullOriginTracer:
    return FullOriginTracer(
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
    base = build_base_model().double()
    child = copy.deepcopy(base)
    apply_lora(child, rank)
    add_massive_activations(base)
    add_massive_activations(child)

    estimate = _estimate(base, child, tokenizer, recon_steps=2000, recon_tolerance=0.0)

    assert estimate == rank


@pytest.mark.parametrize("rank", [4, 8])
def test_recovers_the_rank_when_starting_from_the_base(
    rank: int, tokenizer: FakeTokenizer
) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank)

    estimate = _estimate(base, child, tokenizer, recon_start=ReconstructionStart.base)

    assert estimate == rank


def test_uses_all_layers_when_no_inversion_converges(tokenizer: FakeTokenizer) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, 4)

    estimate = _estimate(base, child, tokenizer, recon_max_error=0.0)

    assert estimate == 4


def test_survives_attention_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    permute_attention(child)

    assert _estimate(model_pair.base, child, tokenizer) == model_pair.rank


def test_survives_mlp_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    permute_mlp(child)

    assert _estimate(model_pair.base, child, tokenizer) == model_pair.rank


def test_survives_scaling_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    scale_attention(child)

    assert _estimate(model_pair.base, child, tokenizer) == model_pair.rank


def test_survives_combined_obfuscation(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    child = copy.deepcopy(model_pair.child)
    permute_attention(child)
    permute_mlp(child)
    scale_attention(child)

    assert _estimate(model_pair.base, child, tokenizer) == model_pair.rank


def test_identical_models_give_a_weaker_peak_than_a_lora(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    """Without a LoRA there is nothing to find, so the peak stays low."""
    unchanged = _tracer(
        model_pair.base, copy.deepcopy(model_pair.base), tokenizer
    ).run()
    fine_tuned = _tracer(model_pair.base, model_pair.child, tokenizer).run()

    assert max(unchanged.layer_peaks.values()) < max(fine_tuned.layer_peaks.values())


def test_reconstruction_converges(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    result = _tracer(model_pair.base, model_pair.child, tokenizer).run()

    assert max(result.reconstruction_error.values()) < 1e-3


def test_is_deterministic_for_a_fixed_seed(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    first = _estimate(model_pair.base, model_pair.child, tokenizer)
    second = _estimate(model_pair.base, model_pair.child, tokenizer)

    assert first == second


@pytest.mark.slow
@pytest.mark.real_models
def test_recovers_the_rank_of_a_real_lora(
    real_lora_f64: InMemoryModel, real_base_f64: TransformersModel
) -> None:
    config = OriginTracerConfig(
        layers=[3, 4, 5, 6],
        top_layer_fraction=1.0,
        recon_steps=2000,
        recon_tolerance=0.0,
    )
    result = FullOriginTracer(real_lora_f64, real_base_f64, config).run()

    assert result.estimated_rank == TRUE_RANK
    assert result.rank_variation == 0
    assert max(result.reconstruction_error.values()) < 1e-6


@pytest.mark.parametrize("target", ["self_attn.q_proj", "self_attn.k_proj"])
def test_a_lora_on_query_or_key_leaves_no_trace(
    target: str, tokenizer: FakeTokenizer
) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank=8, target=target)

    result = _tracer(base, child, tokenizer).run()

    assert max(result.layer_peaks.values()) < 1.0


def test_a_lora_on_the_mlp_is_not_recovered(tokenizer: FakeTokenizer) -> None:
    base = build_base_model()
    child = copy.deepcopy(base)
    apply_lora(child, rank=8, target="mlp.up_proj")

    result = _tracer(base, child, tokenizer).run()

    assert result.estimated_rank != 8
    assert max(result.layer_peaks.values()) < 1.0
    assert max(result.reconstruction_error.values()) < 1e-3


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
