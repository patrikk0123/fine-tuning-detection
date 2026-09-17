import logging
from dataclasses import dataclass, field
from statistics import median_high

from .config import LayerAggregation

logger = logging.getLogger(__name__)

AGGREGATIONS = {
    LayerAggregation.median: median_high,
    LayerAggregation.min: min,
    LayerAggregation.max: max,
}


@dataclass
class OriginTracerResult:
    """Origin Tracer run result.

    Attributes
    ----------
    estimated_rank : int
        Final LoRA rank estimate.
    rank_variation : int
        Spread (max - min) of ranks over the traced layers.
    layer_ranks : dict[int, int]
        LoRA Rank estimate per layer.
    layer_peaks : dict[int, float]
        Sharpness of the biggest drop, per layer.
    top_layers : list[tuple[int, int]]
        (layer index, rank) for the traced layers, strongest signal first.
    reconstruction_error : dict[int, float]
        Error of the MLP inversion, per layer.
    """

    estimated_rank: int
    rank_variation: int
    layer_ranks: dict[int, int]
    layer_peaks: dict[int, float]
    top_layers: list[tuple[int, int]]
    reconstruction_error: dict[int, float] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "estimated_rank": self.estimated_rank,
            "rank_variation": self.rank_variation,
            "top_layers": [index for index, _ in self.top_layers],
        }


def build_result(
    layer_ranks: dict[int, int],
    layer_peaks: dict[int, float],
    top_layer_fraction: float,
    aggregation: LayerAggregation = LayerAggregation.median,
    reconstruction_error: dict[int, float] | None = None,
) -> OriginTracerResult:
    num_top = max(1, int(len(layer_peaks) * top_layer_fraction))
    by_peak = sorted(layer_peaks.items(), key=lambda item: item[1], reverse=True)
    top_layers = [(index, layer_ranks[index]) for index, _ in by_peak[:num_top]]
    top_ranks = [rank for _, rank in top_layers]

    return OriginTracerResult(
        estimated_rank=AGGREGATIONS[aggregation](top_ranks),
        rank_variation=max(top_ranks) - min(top_ranks),
        layer_ranks=layer_ranks,
        layer_peaks=layer_peaks,
        top_layers=top_layers,
        reconstruction_error=reconstruction_error or {},
    )


def log_result(result: OriginTracerResult) -> None:
    logger.info("=" * 60)
    logger.info("Results")
    logger.info(
        f"  Estimated LoRA rank : {result.estimated_rank} ±{result.rank_variation}"
    )
    logger.info(
        f"  Top {len(result.top_layers)} layers by signal:\n"
        + "\n".join(
            f"    layer {index:>3d}  rank={rank}" for index, rank in result.top_layers
        )
    )
    logger.info("=" * 60)
