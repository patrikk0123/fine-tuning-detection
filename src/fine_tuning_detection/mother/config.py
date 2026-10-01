from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DistanceMetric(str, Enum):
    """Distance metric used to compare model weight pairs.

    l2   : mean RMS weight difference across layers — for fully fine-tuned models.
    lora : summed SVD rank of weight difference across layers — for LoRA fine-tuned models.
    """

    l2 = "l2"
    lora = "lora"


@dataclass
class MotherConfig:
    """Configuration for MoTHer.

    Attributes
    ----------
    distance_metric : DistanceMetric
        Pairwise distance metric. "l2" is recommended for full fine-tuning, "lora" for LoRA.
    layers : Optional[list[int]]
        Layer indices to compare (None = all layers).
    lam : float
        How much kurtosis influences the distance score.
    cluster_threshold : Optional[float]
        Hierarchical clustering cut threshold. None = single cluster (no
        clustering). Unit matches the distance metric: weight RMS for "l2",
        integer rank for "lora".
    """

    distance_metric: DistanceMetric = DistanceMetric.l2
    layers: Optional[list[int]] = None
    lam: float = 0.3
    cluster_threshold: Optional[float] = None
