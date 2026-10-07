from unittest.mock import MagicMock

import pytest

from fine_tuning_detection.common import (
    PROVIDERS,
    OpenAICompatibleModel,
    Provider,
    QueryModel,
    parse_api_model,
)

RAW_PROVIDER = Provider(
    "http://localhost:8000/v1", "TEST_API_KEY", "raw", {"max_tokens": 1}
)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(OpenAICompatibleModel, "_client", client)
    return client


def test_parse_api_model() -> None:
    model = parse_api_model("ollama:dummy-model:1b?seed=1&temperature=null")

    assert isinstance(model, QueryModel)
    assert model.name == "ollama:dummy-model:1b?seed=1&temperature=null"
    assert model.model == "dummy-model:1b"
    assert model.provider == PROVIDERS["ollama"]
    assert model.params == {"seed": 1, "temperature": None}


@pytest.mark.parametrize("spec", ["HuggingFace/ModelA", "unknown:model"])
def test_parse_returns_none_for_non_api_models(spec: str) -> None:
    assert parse_api_model(spec) is None


def test_raw_continues_prompt(client: MagicMock) -> None:
    client.completions.create.return_value.choices[0].text = " Paris"
    model = OpenAICompatibleModel("base", "base-model", RAW_PROVIDER)

    assert model.first_tokens(["The capital of France is"]) == ["Paris"]
    client.completions.create.assert_called_once_with(
        model="base-model", prompt="The capital of France is", max_tokens=1
    )


def test_chat_sends_user_message_with_param_overrides(client: MagicMock) -> None:
    client.chat.completions.create.return_value.choices[0].message.content = " Hi"
    model = parse_api_model("ollama:dummy-model:1b?seed=1&temperature=null")
    assert model is not None

    assert model.first_tokens(["hello"]) == ["Hi"]
    client.chat.completions.create.assert_called_once_with(
        model="dummy-model:1b",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=1,
        seed=1,
    )
