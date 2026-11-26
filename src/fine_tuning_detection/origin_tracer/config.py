from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class LayerAggregation(str, Enum):
    """How the kept layers' ranks are reduced to one estimate.

    median : the middle rank
    min    : the smallest rank
             when the inspected layers agree, but a single corrupted layer
             decides the answer on its own.
    max    : the largest rank
    """

    median = "median"
    min = "min"
    max = "max"


class ReconstructionStart(str, Enum):
    """Where the MLP inversion starts its search.

    output : the child's layer output
    base   : the base model's state before the MLP
    """

    output = "output"
    base = "base"


@dataclass
class OriginTracerConfig:
    """Configuration for Origin Tracer.

    Attributes
    ----------
    num_cycles : int
        Random-sampling cycles per layer.
    words_path : Optional[Path]
        Text file with one word per line. None uses the NLTK word list.
    num_tokens : Optional[int]
        Single-token words to use. None uses the hidden size.
    layers : Optional[list[int]]
        Layer indices to trace (None = all).
    top_layer_fraction : float
        Fraction of the traced layers to keep, highest signal first.
    layer_aggregation : LayerAggregation
        How the kept layers' ranks are reduced to one estimate.
    min_rank : int
        Smallest rank the search may report. In real models the first drop
        may be the largest, so the search returns 1 unless it is skipped.
    batch_size : int
        How many single-tokens to push through the models at once (only a speedup).
    recon_steps : int
        Gradient-descent steps for the MLP inversion. Full variant only.
    recon_lr : float
        Step size for the MLP inversion. Full variant only
    recon_tolerance : float
        Stop the MLP inversion once it is this close. 0 runs all the steps.
        Full variant only.
    recon_start : ReconstructionStart
        Where the MLP inversion starts. Full variant only.
    recon_max_error : float
        Layers whose reconstruction error is above this are left out of the
        top layers, their rank is noise. Full variant only.
    seed : int
        RNG seed for reproducibility.
    """

    num_cycles: int = 100
    words_path: Optional[Path] = None
    num_tokens: Optional[int] = None
    layers: Optional[list[int]] = None
    top_layer_fraction: float = 0.10
    layer_aggregation: LayerAggregation = LayerAggregation.median
    min_rank: int = 1
    batch_size: int = 32
    recon_steps: int = 2000
    recon_lr: float = 0.05
    recon_tolerance: float = 1e-14
    recon_start: ReconstructionStart = ReconstructionStart.output
    recon_max_error: float = 1e-8
    seed: int = 42
