import random
from pathlib import Path
from typing import Optional

import nltk


def load_sentences(path: Path, n: int, seed: int) -> list[str]:
    """Sample sentences from a text file, one sentence per line.

    Parameters
    ----------
    path : Path
        Text file with one sentence per line.
    n : int
        Number of sentences to return.
    seed : int
        RNG seed for sampling.

    Returns
    -------
    list[str]
        The sampled sentences, at most n.
    """
    sentences = [
        line.rstrip("\n") for line in path.read_text().splitlines() if line.strip()
    ]
    random.Random(seed).shuffle(sentences)
    return sentences[:n]


def sample_nltk_sentences(
    n: int, seed: int, min_words: int = 5, max_words: int = 20
) -> list[str]:
    """Sample sentences from the NLTK Brown corpus.

    Parameters
    ----------
    n : int
        Number of sentences to return.
    seed : int
        RNG seed for sampling.
    min_words : int
        Shortest sentence to keep, in words.
    max_words : int
        Longest sentence to keep, in words.

    Returns
    -------
    list[str]
        The sampled sentences, at most n.
    """
    nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    sentences = [
        " ".join(sent) for sent in brown.sents() if min_words <= len(sent) <= max_words
    ]
    random.Random(seed).shuffle(sentences)
    return sentences[:n]


def get_sentences(path: Optional[Path], n: int, seed: int) -> list[str]:
    """The sentence set for methods.

    Parameters
    ----------
    path : Optional[Path]
        Text file with one sentence per line. None samples the NLTK Brown corpus.
    n : int
        Number of sentences to return.
    seed : int
        RNG seed for sampling.

    Returns
    -------
    list[str]
        The sampled sentences, at most n.
    """
    if path is None:
        return sample_nltk_sentences(n, seed)
    return load_sentences(path, n, seed)
