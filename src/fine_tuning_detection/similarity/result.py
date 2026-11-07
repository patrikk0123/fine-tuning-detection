import logging
from dataclasses import dataclass

from fine_tuning_detection.common import TimedResult, log_block

logger = logging.getLogger(__name__)

type LayerScores = dict[int, float]


@dataclass
class SimilarityResult(TimedResult):
    """Similarity run result.

    Attributes
    ----------
    mean_similarity : float
        Mean CKA over the compared layers.
    min_similarity : float
        Smallest CKA over the compared layers.
    layer_similarities : LayerScores
        CKA per layer.
    """

    mean_similarity: float
    min_similarity: float
    layer_similarities: LayerScores


def build_result(layer_similarities: LayerScores) -> SimilarityResult:
    scores = list(layer_similarities.values())
    return SimilarityResult(
        mean_similarity=sum(scores) / len(scores),
        min_similarity=min(scores),
        layer_similarities=layer_similarities,
    )


def log_result(result: SimilarityResult) -> None:
    log_block(
        "Results",
        {
            "mean similarity": f"{result.mean_similarity:.4f}",
            "min similarity": f"{result.min_similarity:.4f}",
            "per layer": [
                f"layer {index:>3d}  cka={score:.4f}"
                for index, score in result.layer_similarities.items()
            ],
        },
    )
