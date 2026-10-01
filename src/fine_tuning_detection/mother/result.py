import logging
from dataclasses import dataclass

from fine_tuning_detection.common import log_block

logger = logging.getLogger(__name__)


@dataclass
class MotherResult:
    """MoTHer run result.

    Attributes
    ----------
    kurtosis : dict[str, float]
        Weight kurtosis per model.
    distance_matrix : dict[str, dict[str, float]]
        Weight distance between every two models.
    clusters : list[list[str]]
        Models grouped into families, one tree per cluster.
    trees : list[list[tuple[str, str]]]
        (parent, child) edges of each cluster's tree.
    roots : list[str]
        Root of each tree, the model judged to be the origin of its cluster.
    """

    kurtosis: dict[str, float]
    distance_matrix: dict[str, dict[str, float]]
    clusters: list[list[str]]
    trees: list[list[tuple[str, str]]]
    roots: list[str]


def build_result(
    clusters: list[list[str]],
    trees: list[list[tuple[str, str]]],
    kurtosis: dict[str, float],
    distance_matrix: dict[str, dict[str, float]],
) -> MotherResult:
    children = {child for tree in trees for _, child in tree}
    roots = [
        next(name for name in cluster if name not in children) for cluster in clusters
    ]

    return MotherResult(
        kurtosis=kurtosis,
        distance_matrix=distance_matrix,
        clusters=clusters,
        trees=trees,
        roots=roots,
    )


def log_result(result: MotherResult) -> None:
    fields: dict[str, object] = {"clusters": len(result.clusters)}
    for index, (root, tree) in enumerate(zip(result.roots, result.trees)):
        fields[f"tree {index}"] = [
            f"root {root}  kurtosis={result.kurtosis[root]:.2f}",
            *(
                f"{parent} -> {child}  kurtosis={result.kurtosis[child]:.2f}"
                for parent, child in tree
            ),
        ]
    log_block("Results", fields)
