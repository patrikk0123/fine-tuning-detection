import logging

import nltk
from nltk.corpus import words as nltk_words
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _get_id_if_word_is_single_token(
    tokenizer: PreTrainedTokenizerBase, word: str
) -> int | None:
    word_encoding = tokenizer.encode(word, add_special_tokens=False)
    return word_encoding[0] if len(word_encoding) == 1 else None


def build_token_set(tokenizer: PreTrainedTokenizerBase, n: int) -> list[int]:
    """
    Return up to n token IDs from the NLTK "words" word list where each word tokenizes as one token.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        HuggingFace tokenizer.
    n : int
        Maximum number of token IDs to return.

    Returns
    -------
    list[int]
        List of token IDs, len <= n.
    """
    nltk.download("words", quiet=True)
    vocab: list[str] = nltk_words.words()

    ids: list[int] = []
    seen_ids: set[int] = set()

    for word in vocab:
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
