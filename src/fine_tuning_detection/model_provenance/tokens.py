import logging
import random
from pathlib import Path

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common.tokens import Tokenizer

logger = logging.getLogger(__name__)

# Bump when first token extraction changes to invalidate cached outputs. Part of the cache fingerprint.
TOKEN_SCHEMA_VERSION = 2

PADDING_SIDE = "right"


def load_prompts(sentences_path: Path, num_sentences: int, seed: int) -> list[str]:
    """Sample the prompt set from a prompts file.

    Parameters
    ----------
    sentences_path : Path
        Path to the prompts file, one prompt per line.
    num_sentences : int
        Number of prompts to select.
    seed : int
        RNG seed, so the same prompts are taken across runs.

    Returns
    -------
    list[str]
        The sampled prompts.
    """
    sentences = [
        line.rstrip("\n")
        for line in sentences_path.read_text().splitlines()
        if line.strip()
    ]
    random.Random(seed).shuffle(sentences)

    return sentences[:num_sentences]


def generate_first_tokens(
    model: PreTrainedModel,
    tokenizer: Tokenizer,
    prompts: list[str],
    batch_size: int = 32,
) -> list[str]:
    """Return the most likely next token for each prompt.

    The token is returned as its decoded string, so that models with different vocabularies remain comparable.

    Parameters
    ----------
    model : PreTrainedModel
        Model to query.
    tokenizer : Tokenizer
        Tokenizer belonging to the model.
    prompts : list[str]
        Prompts to run.
    batch_size : int
        Prompts per forward pass.

    Returns
    -------
    list[str]
        Decoded first token per prompt, in prompt order.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = PADDING_SIDE

    results: list[str] = []

    with logging_redirect_tqdm():
        for start in tqdm(
            range(0, len(prompts), batch_size), desc="  batches", leave=False
        ):
            batch = prompts[start : start + batch_size]
            encoding = tokenizer(batch, padding=True, return_tensors="pt").to(
                model.device
            )

            with torch.no_grad():
                logits = model(**encoding).logits  # [B, seq, vocab]

            attention_mask = encoding.attention_mask  # [B, seq]
            last_positions = (
                attention_mask.size(1) - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
            )  # [B]
            batch_indices = torch.arange(logits.size(0), device=logits.device)
            next_token_logits = logits[batch_indices, last_positions]  # [B, vocab]
            predicted_ids = next_token_logits.argmax(dim=-1).tolist()  # [B]
            results.extend(
                str(tokenizer.decode([tok_id])).strip() for tok_id in predicted_ids
            )

    return results
