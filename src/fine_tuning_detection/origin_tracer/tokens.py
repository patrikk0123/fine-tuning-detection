import logging

from fine_tuning_detection.common.tokens import Encoder

logger = logging.getLogger(__name__)


def _get_id_if_word_is_single_token(tokenizer: Encoder, word: str) -> int | None:
    word_encoding = tokenizer.encode(word, add_special_tokens=False)
    return word_encoding[0] if len(word_encoding) == 1 else None


def build_token_set(tokenizer: Encoder, words: list[str], n: int) -> list[int]:
    """
    Return up to n token IDs from words, keeping the words that tokenize as one token.

    Parameters
    ----------
    tokenizer : Encoder
        Anything with a HuggingFace-style `encode`.
    words : list[str]
        Words, taken in order until n IDs are found.
    n : int
        Maximum number of token IDs to return.

    Returns
    -------
    list[int]
        List of token IDs, len <= n.
    """
    ids: list[int] = []
    seen_ids: set[int] = set()

    for word in words:
        token_id = _get_id_if_word_is_single_token(tokenizer, word)
        if token_id is not None and token_id not in seen_ids:
            ids.append(token_id)
            seen_ids.add(token_id)

        if len(ids) == n:
            break

    if len(ids) < n:
        logger.warning(f"Token set: only {len(ids)}/{n} single-token words found.")
    else:
        logger.info(f"Token set: {len(ids)}/{n} words found.")

    return ids
