from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class SimilarityConfig:
    """Configuration for CKA similarity.

    Attributes
    ----------
    sentences_path : Optional[Path]
        Text file with one sentence per line. None samples the NLTK Brown corpus.
    num_sentences : int
        Number of sentences from sentences file used in the method.
    batch_size : int
        Number of sentences processed per forward pass.
    layers : Optional[list[int]]
        Layer indices to compare (None = all).
    seed : int
        RNG seed for reproducibility.
    """

    sentences_path: Optional[Path] = Path("data/sentences.txt")
    num_sentences: int = 1000
    batch_size: int = 32
    layers: Optional[list[int]] = None
    seed: int = 42
