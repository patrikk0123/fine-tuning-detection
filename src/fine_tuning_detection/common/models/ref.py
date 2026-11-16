from dataclasses import dataclass
from typing import Optional, Protocol

import torch
from transformers import PreTrainedModel

from ..tokens import Tokenizer
from .load import transformers_load_merged_adapter, transformers_load_model
from .obfuscation import Transform, obfuscate


class ModelRef(Protocol):
    """A model reference including load function."""

    @property
    def name(self) -> str: ...

    @property
    def dtype(self) -> torch.dtype: ...

    def load(self) -> tuple[PreTrainedModel, Tokenizer]: ...


@dataclass(frozen=True)
class TransformersModel:
    """A model loaded through transformers, from HF or a local path."""

    name: str
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    revision: Optional[str] = None

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        model, tokenizer = transformers_load_model(
            self.name, self.device, {"dtype": self.dtype}, self.revision
        )
        return model.eval(), tokenizer


@dataclass(frozen=True)
class AdapterModel:
    """A LoRA adapter merged onto its base model."""

    name: str
    base: str
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    revision: Optional[str] = None
    base_revision: Optional[str] = None

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        model, tokenizer = transformers_load_merged_adapter(
            self.name,
            self.base,
            self.device,
            self.dtype,
            self.revision,
            self.base_revision,
        )
        return model.eval(), tokenizer


@dataclass(frozen=True)
class ObfuscatedModel:
    """Model obfuscated after loading."""

    ref: ModelRef
    transforms: tuple[Transform, ...]
    seed: int = 0

    @property
    def name(self) -> str:
        transforms = ",".join(t.value for t in self.transforms)
        return f"{self.ref.name} (obfuscated {transforms}, seed {self.seed})"

    @property
    def dtype(self) -> torch.dtype:
        return self.ref.dtype

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        model, tokenizer = self.ref.load()
        obfuscate(model, self.transforms, self.seed)
        return model, tokenizer


@dataclass(frozen=True)
class InMemoryModel:
    """An model constructed in memory."""

    name: str
    model: PreTrainedModel
    tokenizer: Tokenizer

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        return self.model.eval(), self.tokenizer
