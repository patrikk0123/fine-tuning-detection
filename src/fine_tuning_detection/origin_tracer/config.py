from dataclasses import dataclass
from typing import Optional


@dataclass
class OriginTracerConfig:
    """Configuration for Origin Tracer.

    Attributes
    ----------
    num_cycles : int
        Random-sampling cycles per layer.
    num_tokens : Optional[int]
        Single-token words from NLTK.
    top_layer_fraction : float
        Fraction of layers used for final rank estimate.
    seed : int
        RNG seed for reproducibility.
    """

    num_cycles: int = 100
    num_tokens: Optional[int] = None
    top_layer_fraction: float = 0.10
    seed: int = 42
