from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ModelProvenanceConfig:
    """Configuration for Model provenance testing.

    Attributes
    ----------
    sentences_path : Optional[Path]
        Text file with one sentence per line. None samples the NLTK Brown corpus.
    num_sentences : int
        Number of sentences from sentences file used in the test.
    batch_size : int
        Number of prompts processed per forward pass.
    alpha : float
        Significance threshold for statistical tests.
    cache_dir : Optional[str]
        Directory for caching models' first tokens. None disables caching.
    seed : int
        RNG seed for reproducibility.
    """

    sentences_path: Optional[Path] = Path("data/unfinished_sentences.txt")
    num_sentences: int = 1000
    batch_size: int = 32
    alpha: float = 0.05
    cache_dir: Optional[str] = ".provenance_cache"
    seed: int = 42
