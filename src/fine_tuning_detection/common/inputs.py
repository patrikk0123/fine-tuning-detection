import math
from typing import Iterator, NamedTuple, Optional, Protocol

import torch

from .tokens import Tokenizer, ensure_paddable


class Batch(NamedTuple):
    input_ids: torch.Tensor
    attention_mask: torch.Tensor

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(self.input_ids.to(device), self.attention_mask.to(device))


class InputProvider(Protocol):
    """Iterates model's inputs in batches."""

    def __iter__(self) -> Iterator[Batch]: ...

    def __len__(self) -> int:
        """Number of batches."""
        ...


class TokenInputProvider(InputProvider):
    """Single tokens.

    Parameters
    ----------
    token_ids : list[int]
        One token ID per input.
    batch_size : int
        Tokens per batch.
    """

    def __init__(self, token_ids: list[int], batch_size: int) -> None:
        self.token_ids = token_ids
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[Batch]:
        for start in range(0, len(self.token_ids), self.batch_size):
            chunk = self.token_ids[start : start + self.batch_size]
            input_ids = torch.tensor(chunk).unsqueeze(1)
            yield Batch(input_ids, torch.ones_like(input_ids))

    def __len__(self) -> int:
        return math.ceil(len(self.token_ids) / self.batch_size)


class TextInputProvider(InputProvider):
    """Texts, tokenized and padded per batch.

    Parameters
    ----------
    texts : list[str]
        One text per input.
    tokenizer : Tokenizer
        Tokenizer of the model the batches are for.
    batch_size : int
        Texts per batch.
    max_length : Optional[int]
        Truncate texts longer than this many tokens. None doesn't truncate.

    Raises
    ------
    ValueError
        Raised when there are no texts, or one of them is empty.
    """

    def __init__(
        self,
        texts: list[str],
        tokenizer: Tokenizer,
        batch_size: int,
        max_length: Optional[int] = None,
    ) -> None:
        if not texts:
            raise ValueError("No texts.")
        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not be empty.")

        self.texts = texts
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length

        ensure_paddable(tokenizer)

    def __iter__(self) -> Iterator[Batch]:
        for start in range(0, len(self.texts), self.batch_size):
            chunk = self.texts[start : start + self.batch_size]
            encoding = self.tokenizer(
                chunk,
                padding=True,
                truncation=self.max_length is not None,
                max_length=self.max_length,
                return_tensors="pt",
            )
            yield Batch(encoding.input_ids, encoding.attention_mask)

    def __len__(self) -> int:
        return math.ceil(len(self.texts) / self.batch_size)
