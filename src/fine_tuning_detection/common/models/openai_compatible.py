import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, Optional
from urllib.parse import parse_qsl

import yaml
from openai import OpenAI
from tqdm import tqdm

logger = logging.getLogger(__name__)


Mode = Literal["raw", "chat"]


@dataclass(frozen=True)
class Provider:
    """Connection parameters of an API.

    Attributes
    ----------
    base_url : Optional[str]
        API base URL.
    api_key_env : Optional[str]
        Env var holding the API key. None means key not needed.
    mode : Mode
        Endpoint to query.
    params : dict[str, Any]
        Request parameters asking for a single greedy token.
    """

    base_url: Optional[str]
    api_key_env: Optional[str]
    mode: Mode
    params: dict[str, Any] = field(default_factory=dict)


PROVIDERS: dict[str, Provider] = {
    "ollama": Provider(
        "http://localhost:11434/v1",
        None,
        "chat",
        {"max_tokens": 1, "temperature": 0},
    ),
    "mlx": Provider(
        "http://localhost:8080/v1",
        None,
        "raw",
        {"max_tokens": 1, "temperature": 0},
    ),
}


@dataclass(frozen=True)
class OpenAICompatibleModel:
    """A model queried through an OpenAI-compatible API.

    Attributes
    ----------
    name : str
        Model model name including optional request parameters.
    model : str
        Model ID.
    provider : Provider
        API connection parameters.
    params : dict[str, Any]
        Request parameters overriding the provider's.
    concurrency : int
        Number of parallel requests.
    max_retries : int
        Connection retries.
    """

    name: str
    model: str
    provider: Provider
    params: dict[str, Any] = field(default_factory=dict)
    concurrency: int = 8
    max_retries: int = 5

    @property
    def key(self) -> str:
        # name already holds the provider, model and request parameters
        return self.name

    @cached_property
    def _client(self) -> OpenAI:
        env = self.provider.api_key_env
        api_key = os.environ.get(env) if env else "unused"
        if not api_key:
            raise ValueError(f"Set {env} to query {self.name!r}.")
        return OpenAI(
            api_key=api_key,
            base_url=self.provider.base_url,
            max_retries=self.max_retries,
        )

    def _request_params(self) -> dict[str, Any]:
        params = self.provider.params | self.params
        return {key: value for key, value in params.items() if value is not None}

    def _raw(self, prompt: str) -> str:
        response = self._client.completions.create(
            model=self.model, prompt=prompt, **self._request_params()
        )

        return response.choices[0].text or ""

    def _chat(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            **self._request_params(),
        )

        return response.choices[0].message.content or ""

    def first_tokens(self, prompts: list[str]) -> list[str]:
        """Return the most likely next token for each prompt, decoded and stripped, in prompt order."""
        query = self._raw if self.provider.mode == "raw" else self._chat

        with ThreadPoolExecutor(self.concurrency) as pool:
            tokens = list(
                tqdm(
                    pool.map(query, prompts),
                    total=len(prompts),
                    desc="  requests",
                    leave=False,
                )
            )

        return [token.strip() for token in tokens]


def parse_api_model(spec: str) -> Optional[OpenAICompatibleModel]:
    """Parse "provider:model[?key=value&...]" into an API model."""
    provider_name, separator, rest = spec.partition(":")
    if not separator or provider_name not in PROVIDERS:
        return None

    model, _, query = rest.partition("?")
    params = {key: yaml.safe_load(value) for key, value in parse_qsl(query)}

    return OpenAICompatibleModel(spec, model, PROVIDERS[provider_name], params)
