from abc import ABC, abstractmethod
from typing import NamedTuple

import torch
from transformers import PreTrainedTokenizerBase

from .tokens import build_sentence_set


class Batch(NamedTuple):
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class InputProvider(ABC):
    @abstractmethod
    def get_batch(self) -> Batch: ...

    @abstractmethod
    def __len__(self) -> int: ...


class TextInputProvider(InputProvider):
    """Tokenized sentences from the NLTK Brown corpus.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        Text tokenizer.
    n : int
        Number of sentences to sample.
    max_length : int
        Maximum token length per sentence.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        n: int,
        max_length: int = 32,
    ) -> None:
        input_ids, attention_mask = build_sentence_set(tokenizer, n, max_length)
        self._batch = Batch(input_ids=input_ids, attention_mask=attention_mask)

    def get_batch(self) -> Batch:
        return self._batch

    def __len__(self) -> int:
        return self._batch.input_ids.shape[0]
