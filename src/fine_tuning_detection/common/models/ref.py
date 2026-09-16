from dataclasses import dataclass
from typing import Protocol

import torch
from transformers import PreTrainedModel

from ..tokens import Tokenizer
from .load import transformers_load_model


class ModelRef(Protocol):
    """A model reference including load function."""

    @property
    def name(self) -> str: ...

    def load(self) -> tuple[PreTrainedModel, Tokenizer]: ...


@dataclass(frozen=True)
class TransformersModel:
    """A model loaded through transformers, from HF or a local path."""

    name: str
    device: str = "cpu"
    dtype: torch.dtype = torch.float32

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        model, tokenizer = transformers_load_model(
            self.name, self.device, {"dtype": self.dtype}
        )
        return model.eval(), tokenizer


@dataclass(frozen=True)
class InMemoryModel:
    """An model constructed in memory."""

    name: str
    model: PreTrainedModel
    tokenizer: Tokenizer

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        return self.model.eval(), self.tokenizer
