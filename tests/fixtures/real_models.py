import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedModel

from fine_tuning_detection.common import (
    InMemoryModel,
    TransformersModel,
    transformers_load_tokenizer,
)
from fine_tuning_detection.common.tokens import Tokenizer

BASE = "HuggingFaceTB/SmolLM2-135M"
ADAPTER = "hfm8tr/smollm2-135m-smoltalk-lora"
CONTROL = "HuggingFaceTB/SmolLM-135M"
TRUE_RANK = 8


def _merged(dtype: torch.dtype) -> tuple[PreTrainedModel, Tokenizer]:
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype, device_map="cpu")
    adapted = PeftModel.from_pretrained(base, ADAPTER, torch_device="cpu")
    merged = adapted.merge_and_unload().eval()
    return merged, transformers_load_tokenizer(BASE)


@pytest.fixture(scope="session")
def real_base() -> TransformersModel:
    return TransformersModel(BASE, "cpu", torch.float32)


@pytest.fixture(scope="session")
def real_lora() -> InMemoryModel:
    return InMemoryModel(ADAPTER, *_merged(torch.float32))


@pytest.fixture(scope="session")
def real_base_f64() -> TransformersModel:
    return TransformersModel(BASE, "cpu", torch.float64)


@pytest.fixture(scope="session")
def real_lora_f64() -> InMemoryModel:
    return InMemoryModel(ADAPTER, *_merged(torch.float64))


@pytest.fixture(scope="session")
def real_control() -> TransformersModel:
    return TransformersModel(CONTROL, "cpu", torch.float32)
