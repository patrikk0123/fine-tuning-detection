import copy
from dataclasses import dataclass
from pathlib import Path

import pytest
from transformers import PreTrainedModel

from fine_tuning_detection.common import InMemoryModel, ModelRef, TransformersModel
from fine_tuning_detection.common.tokens import Tokenizer
from fine_tuning_detection.model_provenance import (
    ModelProvenanceConfig,
    ModelProvenanceTester,
)
from tests.fixtures.models import apply_full_finetune, apply_lora, build_base_model
from tests.fixtures.tokenizer import FakeTokenizer

NUM_PROMPTS = 120


@dataclass
class CountingModel:
    """A ModelRef that counts how often it was asked to load."""

    name: str
    model: PreTrainedModel
    tokenizer: Tokenizer
    loads: int = 0

    @property
    def key(self) -> str:
        return self.name

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        self.loads += 1
        return self.model, self.tokenizer


@pytest.fixture
def sentences_path(tmp_path: Path) -> Path:
    path = tmp_path / "sentences.txt"
    lines = [f"prompt number {i} about thing {i * 7 % 13}" for i in range(NUM_PROMPTS)]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def config(sentences_path: Path) -> ModelProvenanceConfig:
    return ModelProvenanceConfig(
        sentences_path=sentences_path,
        num_sentences=NUM_PROMPTS,
        batch_size=16,
        cache_dir=None,
    )


@pytest.fixture
def refs(tokenizer: FakeTokenizer) -> dict[str, ModelRef]:
    base = build_base_model(seed=0)
    control_a = build_base_model(seed=1)

    lora = copy.deepcopy(base)
    apply_lora(lora, rank=8)

    full = copy.deepcopy(base)
    apply_full_finetune(full)

    # derived from a control
    control_a_lora = copy.deepcopy(control_a)
    apply_lora(control_a_lora, rank=8)

    return {
        "base": InMemoryModel("base", base, tokenizer),
        "lora": InMemoryModel("lora", lora, tokenizer),
        "full": InMemoryModel("full", full, tokenizer),
        "independent": InMemoryModel(
            "independent", build_base_model(seed=3), tokenizer
        ),
        "control_a_lora": InMemoryModel("control_a_lora", control_a_lora, tokenizer),
        "control_a": InMemoryModel("control_a", control_a, tokenizer),
        "control_b": InMemoryModel("control_b", build_base_model(seed=2), tokenizer),
    }


def _run(refs: dict[str, ModelRef], child: str, config: ModelProvenanceConfig) -> bool:
    tester = ModelProvenanceTester(
        refs[child],
        refs["base"],
        [refs["control_a"], refs["control_b"]],
        config,
    )
    return tester.run().is_base


def test_lora_child_is_derived(
    refs: dict[str, ModelRef], config: ModelProvenanceConfig
) -> None:
    assert _run(refs, "lora", config)


def test_full_finetune_child_is_derived(
    refs: dict[str, ModelRef], config: ModelProvenanceConfig
) -> None:
    assert _run(refs, "full", config)


def test_child_derived_from_a_control_is_not_derived_from_the_base(
    refs: dict[str, ModelRef], config: ModelProvenanceConfig
) -> None:
    assert not _run(refs, "control_a_lora", config)


def test_warm_cache_never_loads_base_or_controls(
    refs: dict[str, ModelRef],
    tokenizer: FakeTokenizer,
    config: ModelProvenanceConfig,
    tmp_path: Path,
) -> None:
    """Cache hit must mean no model load, since loading is the expensive part."""
    counting = {
        name: CountingModel(name, refs[name].load()[0], tokenizer)
        for name in ("base", "control_a", "control_b")
    }
    cached = ModelProvenanceConfig(
        sentences_path=config.sentences_path,
        num_sentences=config.num_sentences,
        batch_size=config.batch_size,
        cache_dir=str(tmp_path / "cache"),
    )
    controls: list[ModelRef] = [counting["control_a"], counting["control_b"]]

    first = ModelProvenanceTester(
        refs["lora"], counting["base"], controls, cached
    ).run()
    loads_after_first = {name: ref.loads for name, ref in counting.items()}

    second = ModelProvenanceTester(
        refs["lora"], counting["base"], controls, cached
    ).run()
    loads_after_second = {name: ref.loads for name, ref in counting.items()}

    assert loads_after_first == {"base": 1, "control_a": 1, "control_b": 1}
    assert loads_after_second == loads_after_first
    assert second == first


@pytest.mark.slow
@pytest.mark.real_models
def test_finds_the_base_of_a_real_lora(
    real_lora: InMemoryModel,
    real_base: TransformersModel,
    real_control: TransformersModel,
) -> None:
    config = ModelProvenanceConfig(num_sentences=200, cache_dir=None)
    result = ModelProvenanceTester(real_lora, real_base, [real_control], config).run()

    assert result.is_base
    assert result.base_agreement > 0.8
    assert max(result.control_agreements.values()) < 0.6
