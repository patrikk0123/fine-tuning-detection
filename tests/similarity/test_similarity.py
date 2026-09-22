import copy
import dataclasses
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from fine_tuning_detection.common import InMemoryModel, TransformersModel
from fine_tuning_detection.common.models.obfuscation import (
    permute_attention,
    permute_mlp,
    scale_attention,
    scale_mlp,
)
from fine_tuning_detection.similarity import (
    Similarity,
    SimilarityConfig,
    SimilarityResult,
)
from tests.fixtures.models import (
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
    ModelPair,
    apply_full_finetune,
    apply_lora,
    build_base_model,
)
from tests.fixtures.tokenizer import FakeTokenizer

NUM_SENTENCES = 60


@pytest.fixture
def sentences_path(tmp_path: Path) -> Path:
    path = tmp_path / "sentences.txt"
    lines = [
        f"sentence number {i} about thing {i * 7 % 13}" for i in range(NUM_SENTENCES)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _config(sentences_path: Path, **overrides: object) -> SimilarityConfig:
    defaults = SimilarityConfig(
        sentences_path=sentences_path,
        num_sentences=NUM_SENTENCES,
        batch_size=16,
    )
    return dataclasses.replace(defaults, **overrides)


def _compare(
    base: torch.nn.Module,
    candidate: torch.nn.Module,
    tokenizer: FakeTokenizer,
    sentences_path: Path,
    **overrides: object,
) -> SimilarityResult:
    return Similarity(
        InMemoryModel("candidate", candidate, tokenizer),
        InMemoryModel("base", base, tokenizer),
        _config(sentences_path, **overrides),
    ).run()


def test_identical_models_are_perfectly_similar(
    tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    base = build_base_model()

    result = _compare(base, copy.deepcopy(base), tokenizer, sentences_path)

    assert result.min_similarity == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("rank", [2, 8, 16])
def test_a_lora_fine_tune_stays_similar(
    rank: int, tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    base = build_base_model()
    candidate = copy.deepcopy(base)
    apply_lora(candidate, rank)

    result = _compare(base, candidate, tokenizer, sentences_path)

    assert result.min_similarity > 0.85


@pytest.mark.parametrize("scale", [0.03, 0.1, 0.3])
def test_a_full_fine_tune_stays_similar(
    scale: float, tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    base = build_base_model()
    candidate = copy.deepcopy(base)
    apply_full_finetune(candidate, scale=scale)

    result = _compare(base, candidate, tokenizer, sentences_path)

    assert result.min_similarity > 0.85


def test_independently_trained_models_are_not_similar(
    tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    result = _compare(
        build_base_model(seed=0), build_base_model(seed=3), tokenizer, sentences_path
    )

    assert result.mean_similarity < 0.5


def test_obfuscation_does_not_change_the_score(
    model_pair: ModelPair, tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    obfuscated = copy.deepcopy(model_pair.candidate)
    for seed, obfuscate in enumerate(
        (permute_attention, permute_mlp, scale_attention, scale_mlp)
    ):
        obfuscate(obfuscated, seed=seed)

    plain = _compare(model_pair.base, model_pair.candidate, tokenizer, sentences_path)
    rewritten = _compare(model_pair.base, obfuscated, tokenizer, sentences_path)

    assert rewritten.layer_similarities == pytest.approx(
        plain.layer_similarities, abs=1e-4
    )


def test_compares_only_the_requested_layers(
    model_pair: ModelPair, tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    result = _compare(
        model_pair.base,
        model_pair.candidate,
        tokenizer,
        sentences_path,
        layers=[1, 2],
    )

    assert list(result.layer_similarities) == [1, 2]


def test_rejects_a_model_of_another_shape(
    tokenizer: FakeTokenizer, sentences_path: Path
) -> None:
    shallow = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=HIDDEN_SIZE,
            intermediate_size=2 * HIDDEN_SIZE,
            num_hidden_layers=NUM_LAYERS - 1,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_HEADS,
            vocab_size=VOCAB_SIZE,
        )
    ).eval()

    with pytest.raises(ValueError):
        _compare(build_base_model(), shallow, tokenizer, sentences_path)


@pytest.mark.slow
@pytest.mark.real_models
def test_separates_a_real_lora_from_an_unrelated_model(
    real_lora: InMemoryModel,
    real_base: TransformersModel,
    real_control: TransformersModel,
) -> None:
    config = SimilarityConfig(num_sentences=100)

    derived = Similarity(real_lora, real_base, config).run()
    unrelated = Similarity(real_lora, real_control, config).run()

    assert derived.min_similarity > 0.99
    assert unrelated.mean_similarity < 0.9
    assert unrelated.min_similarity < 0.5
