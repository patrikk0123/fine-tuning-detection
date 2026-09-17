import pytest
import torch
from transformers import PreTrainedModel

from fine_tuning_detection.common import TextInputProvider, transformers_load_model
from fine_tuning_detection.common.tokens import Tokenizer
from fine_tuning_detection.model_provenance import generate_first_tokens

# SmolLM2 - RoPE, GPT-2 - absolute positions
MODELS = ["HuggingFaceTB/SmolLM2-135M", "openai-community/gpt2"]

type Loaded = dict[str, tuple[PreTrainedModel, Tokenizer]]


def _unpadded_first_tokens(
    model: PreTrainedModel, tokenizer: Tokenizer, prompts: list[str]
) -> list[str]:
    """One prompt per forward pass, no padding."""
    tokens = []
    for prompt in prompts:
        encoding = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**encoding).logits
        token_id = int(logits[0, -1].argmax())
        tokens.append(str(tokenizer.decode([token_id])).strip())
    return tokens


@pytest.fixture(scope="module")
def loaded() -> Loaded:
    models: Loaded = {}
    for name in MODELS:
        model, tokenizer = transformers_load_model(name, device="cpu")
        models[name] = (model.eval(), tokenizer)
    return models


@pytest.mark.slow
@pytest.mark.parametrize("name", MODELS)
def test_batched_matches_unpadded(
    name: str, loaded: Loaded, prompts: list[str]
) -> None:
    """Batched and one-at-a-time runs must agree."""
    model, tokenizer = loaded[name]

    assert generate_first_tokens(
        model, TextInputProvider(prompts, tokenizer, 4)
    ) == _unpadded_first_tokens(model, tokenizer, prompts)


@pytest.mark.slow
@pytest.mark.parametrize("name", MODELS)
def test_batch_size_does_not_change_outputs(
    name: str, loaded: Loaded, prompts: list[str]
) -> None:
    """Results must not depend on how prompts are grouped."""
    model, tokenizer = loaded[name]

    assert generate_first_tokens(model, TextInputProvider(prompts, tokenizer, 1)) == (
        generate_first_tokens(model, TextInputProvider(prompts, tokenizer, 8))
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", MODELS)
def test_ignores_tokenizer_padding_side(
    name: str, loaded: Loaded, prompts: list[str]
) -> None:
    model, tokenizer = loaded[name]
    tokenizer.padding_side = "left"

    assert generate_first_tokens(
        model, TextInputProvider(prompts, tokenizer, 4)
    ) == _unpadded_first_tokens(model, tokenizer, prompts)


@pytest.mark.slow
def test_identical_models_agree_completely(loaded: Loaded, prompts: list[str]) -> None:
    model, tokenizer = loaded[MODELS[0]]

    first = generate_first_tokens(model, TextInputProvider(prompts, tokenizer, 4))
    second = generate_first_tokens(model, TextInputProvider(prompts, tokenizer, 4))

    assert first == second
