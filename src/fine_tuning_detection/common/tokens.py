import logging
from typing import Protocol

from transformers import BatchEncoding

logger = logging.getLogger(__name__)


class Encoder(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


class Tokenizer(Encoder, Protocol):
    pad_token: str | None
    eos_token: str | None
    padding_side: str

    def __call__(
        self,
        text: str | list[str],
        *,
        padding: bool | str = ...,
        truncation: bool | str | None = ...,
        max_length: int | None = ...,
        return_tensors: str | None = ...,
    ) -> BatchEncoding: ...

    def decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = ...,
        **kwargs: object,
    ) -> str | list[str]: ...


PADDING_SIDE = "right"


def ensure_paddable(tokenizer: Tokenizer) -> None:
    """Make a tokenizer safe to batch with."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = PADDING_SIDE
