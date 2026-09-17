import logging
from typing import Protocol

import nltk
import torch
from transformers import BatchEncoding, PreTrainedTokenizerBase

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


def build_sentence_set(
    tokenizer: PreTrainedTokenizerBase,
    n: int,
    max_length: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    nltk.download("brown", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    from nltk.corpus import brown

    raw_sentences: list[str] = []
    for sent in brown.sents():
        text = " ".join(sent)
        if 5 <= len(sent) <= 20:  # short-to-medium sentences only
            raw_sentences.append(text)
        if len(raw_sentences) >= n * 3:
            break

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoding = tokenizer(
        raw_sentences,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    seen: set[tuple[int, ...]] = set()
    input_ids_out: list[torch.Tensor] = []
    masks_out: list[torch.Tensor] = []

    for ids, mask in zip(encoding.input_ids, encoding.attention_mask):
        real_ids = tuple(ids[mask.bool()].tolist())
        if len(real_ids) < 4 or real_ids in seen:
            continue
        input_ids_out.append(ids)
        masks_out.append(mask)
        seen.add(real_ids)
        if len(input_ids_out) >= n:
            break

    if len(input_ids_out) < n:
        logger.warning(f"Sentence set: only {len(input_ids_out)}/{n} sentences found.")
    else:
        logger.info(f"Sentence set: {len(input_ids_out)} sentences (requested {n})")

    return torch.stack(input_ids_out), torch.stack(masks_out)
