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
    def key(self) -> str:
        """Identifies the loaded weights, the name plus anything else they depend on."""
        ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def device(self) -> str: ...

    def load(self) -> tuple[PreTrainedModel, Tokenizer]: ...


def _at_revision(name: str, revision: Optional[str]) -> str:
    return name if revision is None else f"{name}@{revision}"


@dataclass(frozen=True)
class TransformersModel:
    """A model loaded through transformers, from HF or a local path."""

    name: str
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    revision: Optional[str] = None

    @property
    def key(self) -> str:
        return _at_revision(self.name, self.revision)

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

    @property
    def key(self) -> str:
        adapter = _at_revision(self.name, self.revision)
        return f"{adapter} on {_at_revision(self.base, self.base_revision)}"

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

    def _obfuscated(self, label: str) -> str:
        transforms = ",".join(t.value for t in self.transforms)
        return f"{label} (obfuscated {transforms}, seed {self.seed})"

    @property
    def name(self) -> str:
        return self._obfuscated(self.ref.name)

    @property
    def key(self) -> str:
        return self._obfuscated(self.ref.key)

    @property
    def dtype(self) -> torch.dtype:
        return self.ref.dtype

    @property
    def device(self) -> str:
        return self.ref.device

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
    def key(self) -> str:
        return self.name

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    @property
    def device(self) -> str:
        return self.model.device.type

    def load(self) -> tuple[PreTrainedModel, Tokenizer]:
        return self.model.eval(), self.tokenizer
