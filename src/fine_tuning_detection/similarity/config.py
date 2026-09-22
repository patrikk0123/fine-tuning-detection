from dataclasses import dataclass
from typing import Optional


@dataclass
class SimilarityConfig:
    """Configuration for CKA similarity.

    Attributes
    ----------
    num_sentences : int
        Number of sentences to use.
    layers : Optional[list[int]]
        List of layer indices to compare (None = all layers).
    seed : int
        RNG seed.
    """

    num_sentences: int = 100
    layers: Optional[list[int]] = None
    seed: int = 42
