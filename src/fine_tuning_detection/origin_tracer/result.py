import logging
import math
from collections.abc import Collection
from dataclasses import dataclass, field
from statistics import median_high
from typing import Optional

from fine_tuning_detection.common import TimedResult, log_block

from .config import LayerAggregation

logger = logging.getLogger(__name__)

type LayerRanks = dict[int, int]
type LayerScores = dict[int, float]

AGGREGATIONS = {
    LayerAggregation.median: median_high,
    LayerAggregation.min: min,
    LayerAggregation.max: max,
}


@dataclass
class OriginTracerResult(TimedResult):
    """Origin Tracer run result.

    Attributes
    ----------
    estimated_rank : int
        Final LoRA rank estimate.
    rank_variation : int
        Spread (max - min) of ranks over the traced layers.
    layer_ranks : LayerRanks
        LoRA Rank estimate per layer.
    layer_peaks : LayerScores
        Sharpness of the biggest drop, per layer.
    top_layers : list[tuple[int, int]]
        (layer index, rank) for the traced layers, strongest signal first.
    reconstruction_error : LayerScores
        Error of the MLP inversion, per layer.
    """

    estimated_rank: int
    rank_variation: int
    layer_ranks: LayerRanks
    layer_peaks: LayerScores
    top_layers: list[tuple[int, int]]
    reconstruction_error: LayerScores = field(default_factory=dict)


def build_result(
    layer_ranks: LayerRanks,
    layer_peaks: LayerScores,
    top_layer_fraction: float,
    aggregation: LayerAggregation = LayerAggregation.median,
    reconstruction_error: LayerScores | None = None,
    candidate_layers: Optional[Collection[int]] = None,
) -> OriginTracerResult:
    num_top = max(1, int(len(layer_peaks) * top_layer_fraction))
    # only candidate layers can be top layers (None = all), skip NaN peaks
    candidate_peaks = [
        (index, peak)
        for index, peak in layer_peaks.items()
        if (candidate_layers is None or index in candidate_layers)
        and math.isfinite(peak)
    ]
    by_peak = sorted(candidate_peaks, key=lambda item: item[1], reverse=True)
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
    log_block(
        "Results",
        {
            "estimated rank": f"{result.estimated_rank} ±{result.rank_variation}",
            "top layers": [
                f"layer {index:>3d}  rank={rank}" for index, rank in result.top_layers
            ],
        },
    )
