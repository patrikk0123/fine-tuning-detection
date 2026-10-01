import copy

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from fine_tuning_detection.common import InMemoryModel
from fine_tuning_detection.mother import (
    DistanceMetric,
    MotherConfig,
    MotherDetector,
    MotherResult,
)
from tests.fixtures.models import (
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
    ModelPair,
    apply_full_finetune,
    build_base_model,
)
from tests.fixtures.tokenizer import FakeTokenizer


def _recover(
    models: dict[str, torch.nn.Module],
    tokenizer: FakeTokenizer,
    config: MotherConfig = MotherConfig(),
) -> MotherResult:
    return MotherDetector(
        [InMemoryModel(name, model, tokenizer) for name, model in models.items()],
        config=config,
    ).run()


def _fine_tune(model: torch.nn.Module, seed: int) -> torch.nn.Module:
    child = copy.deepcopy(model)
    apply_full_finetune(child, seed=seed)
    return child


def _undirected(result: MotherResult) -> set[frozenset[str]]:
    return {frozenset(edge) for tree in result.trees for edge in tree}


def test_identical_models_have_no_distance(tokenizer: FakeTokenizer) -> None:
    base = build_base_model()

    result = _recover({"a": base, "b": copy.deepcopy(base)}, tokenizer)

    assert result.distance_matrix["a"]["b"] == 0.0


def test_rank_distance_counts_the_lora_rank_in_every_layer(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    result = _recover(
        {"base": model_pair.base, "candidate": model_pair.candidate},
        tokenizer,
        MotherConfig(distance_metric=DistanceMetric.lora),
    )

    assert result.distance_matrix["base"]["candidate"] == model_pair.rank * NUM_LAYERS


def test_compares_only_the_requested_layers(
    model_pair: ModelPair, tokenizer: FakeTokenizer
) -> None:
    result = _recover(
        {"base": model_pair.base, "candidate": model_pair.candidate},
        tokenizer,
        MotherConfig(distance_metric=DistanceMetric.lora, layers=[1, 2]),
    )

    assert result.distance_matrix["base"]["candidate"] == model_pair.rank * 2


def test_recovers_a_fine_tuning_chain(tokenizer: FakeTokenizer) -> None:
    base = build_base_model()
    child = _fine_tune(base, seed=1)
    grandchild = _fine_tune(child, seed=2)

    result = _recover(
        {"grandchild": grandchild, "base": base, "child": child}, tokenizer
    )

    assert _undirected(result) == {
        frozenset({"base", "child"}),
        frozenset({"child", "grandchild"}),
    }


def test_splits_unrelated_families(tokenizer: FakeTokenizer) -> None:
    first = build_base_model(seed=0)
    second = build_base_model(seed=3)

    result = _recover(
        {
            "first": first,
            "first-ft": _fine_tune(first, seed=1),
            "second": second,
            "second-ft": _fine_tune(second, seed=2),
        },
        tokenizer,
        MotherConfig(cluster_threshold=0.01),
    )

    assert {frozenset(cluster) for cluster in result.clusters} == {
        frozenset({"first", "first-ft"}),
        frozenset({"second", "second-ft"}),
    }
    assert len(result.roots) == 2
    assert _undirected(result) == {
        frozenset({"first", "first-ft"}),
        frozenset({"second", "second-ft"}),
    }


def test_rejects_a_model_of_another_shape(tokenizer: FakeTokenizer) -> None:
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
        _recover({"base": build_base_model(), "shallow": shallow}, tokenizer)
