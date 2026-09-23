import logging

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import Batch, TextInputProvider, vocabulary_size

logger = logging.getLogger(__name__)

# Bump when first token extraction changes to invalidate cached outputs. Part of the cache fingerprint.
TOKEN_SCHEMA_VERSION = 2


def _within_vocabulary(batch: Batch, model: PreTrainedModel) -> Batch:
    """Clamps token IDs outside the model's vocabulary."""
    vocab_size = vocabulary_size(model)
    if vocab_size is None or int(batch.input_ids.max()) < vocab_size:
        return batch

    logger.warning(
        f"Prompts contain token IDs out of model vocabulary of {vocab_size}."
    )

    return Batch(batch.input_ids.clamp(max=vocab_size - 1), batch.attention_mask)


def generate_first_tokens(
    model: PreTrainedModel, inputs: TextInputProvider
) -> list[str]:
    """Return the most likely next token for each prompt.

    The token is returned as its decoded string, so that models with different vocabularies remain comparable.

    Parameters
    ----------
    model : PreTrainedModel
        Model to query.
    inputs : TextInputProvider
        Prompts, batched with the model's tokenizer.

    Returns
    -------
    list[str]
        Decoded first token per prompt, in prompt order.
    """
    results: list[str] = []

    with logging_redirect_tqdm():
        for batch in tqdm(inputs, desc="  batches", leave=False):
            batch = batch.to(model.device)
            batch = _within_vocabulary(batch, model)

            with torch.no_grad():
                logits = model(
                    input_ids=batch.input_ids, attention_mask=batch.attention_mask
                ).logits  # [B, seq, vocab]

            attention_mask = batch.attention_mask  # [B, seq]
            last_positions = (
                attention_mask.size(1) - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
            )  # [B]
            batch_indices = torch.arange(logits.size(0), device=logits.device)
            next_token_logits = logits[batch_indices, last_positions]  # [B, vocab]
            predicted_ids = next_token_logits.argmax(dim=-1).tolist()  # [B]
            results.extend(
                str(inputs.tokenizer.decode([tok_id])).strip()
                for tok_id in predicted_ids
            )

    return results
