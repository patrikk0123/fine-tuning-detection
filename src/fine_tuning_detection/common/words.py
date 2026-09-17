import random
from pathlib import Path
from typing import Optional

import nltk


def load_words(path: Path, seed: int) -> list[str]:
    """Words from a text file, one word per line.

    Parameters
    ----------
    path : Path
        Text file with one word per line.
    seed : int
        RNG seed for sampling.

    Returns
    -------
    list[str]
        Every word in the file.
    """
    words = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    random.Random(seed).shuffle(words)
    return words


def sample_nltk_words(seed: int) -> list[str]:
    """The NLTK word list.

    Parameters
    ----------
    seed : int
        RNG seed for sampling.

    Returns
    -------
    list[str]
        Every word in the corpus.
    """
    nltk.download("words", quiet=True)
    from nltk.corpus import words

    vocabulary = list(words.words())
    random.Random(seed).shuffle(vocabulary)
    return vocabulary


def get_words(path: Optional[Path], seed: int) -> list[str]:
    """The word set for methods.

    Parameters
    ----------
    path : Optional[Path]
        Text file with one word per line. None uses the NLTK word list.
    seed : int
        RNG seed for sampling.

    Returns
    -------
    list[str]
        Words.
    """
    if path is None:
        return sample_nltk_words(seed)
    return load_words(path, seed)
