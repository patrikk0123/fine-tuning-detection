from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelProvenanceConfig:
    """Configuration for Model provenance testing.

    Attributes
    ----------
    sentences_path: Path
        Path to text file with sentences.
    num_sentences : int
        Number of sentences from sentences file used in the test.
    batch_size : int
        Number of prompts processed per forward pass.
    alpha : float
        Significance threshold for statistical tests.
    seed : int
        RNG seed for reproducibility.
    """

    sentences_path: Path = Path("data/unfinished_sentences.txt")
    num_sentences: int = 1000
    batch_size: int = 32
    alpha: float = 0.05
    seed: int = 42
