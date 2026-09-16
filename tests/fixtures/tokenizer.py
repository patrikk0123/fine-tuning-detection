"""A tiny tokenizer for synthetic models: no vocabulary file, no download."""

import pytest
import torch
from transformers import BatchEncoding

from .models import VOCAB_SIZE


class FakeTokenizer:
    """Satisfies `Tokenizer`."""

    pad_token: str | None = None
    eos_token: str | None = "<eos>"
    padding_side: str = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) > 8:
            return [1, 2]
        return [abs(hash(text)) % (VOCAB_SIZE - 1) + 1]

    def __call__(
        self,
        text: str | list[str],
        *,
        padding: bool | str = True,
        truncation: bool | str | None = None,
        max_length: int | None = None,
        return_tensors: str | None = "pt",
    ) -> BatchEncoding:
        texts = [text] if isinstance(text, str) else text
        rows = [[i for word in t.split() for i in self.encode(word)] for t in texts]
        if truncation and max_length:
            rows = [row[:max_length] for row in rows]

        width = (
            max_length
            if padding == "max_length" and max_length
            else max(map(len, rows))
        )
        input_ids = torch.zeros(len(rows), width, dtype=torch.long)
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, : len(row)] = torch.tensor(row)
            attention_mask[i, : len(row)] = 1

        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})

    def decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = False,
        **kwargs: object,
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        return " ".join(str(i) for i in ids)


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()
