import logging
from itertools import combinations
from typing import Optional, Sequence

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    ModelRef,
    ParameterFilter,
    check_model_compatibility,
    log_block,
    resolve_layers,
)

from .config import DistanceMetric, MotherConfig
from .mother import layer_l2_distance, layer_rank_distance, model_kurtosis
from .result import MotherResult, build_result, log_result

logger = logging.getLogger(__name__)


def default_parameter_filter(_name: str, param: nn.Parameter) -> bool:
    return param.dim() == 2


class MotherDetector:
    """MoTHer: recovers which models were fine-tuned from which, based on their weights."""

    models: list[PreTrainedModel]
    names: list[str]
    parameter_filter: ParameterFilter
    config: MotherConfig
    layer_indices: list[int]
    model_layers: list[list[nn.Module]]

    def __init__(
        self,
        models: Sequence[ModelRef],
        parameter_filter: Optional[ParameterFilter] = None,
        config: Optional[MotherConfig] = None,
    ) -> None:
        self.models = [model.load()[0] for model in models]
        self.names = [model.name for model in models]
        for model in self.models[1:]:
            if not check_model_compatibility(self.models[0], model):
                raise ValueError("Models are not compatible!")

        self.parameter_filter = parameter_filter or default_parameter_filter
        self.config = config or MotherConfig()

        layers = [resolve_layers(m, self.config.layers) for m in self.models]
        self.layer_indices = list(layers[0])
        self.model_layers = [list(model_layers.values()) for model_layers in layers]

    def _extract_layer_params(self, layer: nn.Module) -> list[tuple[str, torch.Tensor]]:
        return [
            (name, param)
            for name, param in layer.named_parameters()
            if self.parameter_filter(name, param)
        ]

    def _compute_kurtosis(self) -> dict[str, float]:
        kurtosis: dict[str, float] = {}

        with logging_redirect_tqdm():
            for name, model_layers in tqdm(
                zip(self.names, self.model_layers),
                total=len(self.names),
                desc="Kurtosis",
            ):
                layers_params = [self._extract_layer_params(l) for l in model_layers]
                ku = model_kurtosis(layers_params)
                kurtosis[name] = ku
                logger.debug(f"{name}: kurtosis={ku:.2f}")

        return kurtosis

    def _compute_distance_matrix(self) -> np.ndarray:
        n = len(self.models)
        distance_matrix = np.zeros((n, n))
        pairs = list(combinations(range(n), 2))

        with logging_redirect_tqdm():
            for i, j in tqdm(pairs, desc="Distance matrix"):
                layer_distances: list[float] = []

                for li_idx in range(len(self.layer_indices)):
                    model_a_params = self._extract_layer_params(
                        self.model_layers[i][li_idx]
                    )
                    model_b_params = self._extract_layer_params(
                        self.model_layers[j][li_idx]
                    )

                    if self.config.distance_metric == DistanceMetric.l2:
                        layer_distance = layer_l2_distance(
                            model_a_params, model_b_params
                        )
                    else:
                        layer_distance = layer_rank_distance(
                            model_a_params, model_b_params
                        )
                    layer_distances.append(layer_distance)

                if self.config.distance_metric == DistanceMetric.l2:
                    model_distance = float(np.mean(layer_distances))
                else:
                    model_distance = float(np.sum(layer_distances))

                distance_matrix[i, j] = distance_matrix[j, i] = model_distance
                logger.debug(
                    f"  dist({self.names[i]!r}, {self.names[j]!r}) = {model_distance:.6f}"
                )

        return distance_matrix

    def _find_clusters(self, distance_matrix: np.ndarray) -> list[list[str]]:
        if self.config.cluster_threshold is None or len(self.names) < 3:
            return [list(self.names)]

        condensed = squareform(distance_matrix, checks=False)
        Z = linkage(condensed, method="average")
        labels = fcluster(Z, t=self.config.cluster_threshold, criterion="distance")

        clusters: dict[int, list[str]] = {}
        for name, label in zip(self.names, labels):
            clusters.setdefault(int(label), []).append(name)

        return list(clusters.values())

    def _build_tree(
        self,
        cluster_names: list[str],
        distance_matrix: np.ndarray,
        kurtosis: dict[str, float],
    ) -> list[tuple[str, str]]:
        if len(cluster_names) == 1:
            return []

        idx = [self.names.index(n) for n in cluster_names]
        sub_distance_matrix = distance_matrix[np.ix_(idx, idx)]
        ku = np.array([kurtosis[name] for name in cluster_names])
        T = (ku.reshape(1, -1) > ku.reshape(-1, 1)).astype(float)
        nonzero = sub_distance_matrix[sub_distance_matrix > 0]
        mean_distance = float(nonzero.mean()) if nonzero.size > 0 else 1.0

        adjusted_dist = sub_distance_matrix + self.config.lam * mean_distance * T

        graph = nx.DiGraph()

        for name in cluster_names:
            graph.add_node(name)

        for i, ni in enumerate(cluster_names):
            for j, nj in enumerate(cluster_names):
                if i != j:
                    graph.add_edge(ni, nj, weight=float(adjusted_dist[i, j]))

        tree = nx.minimum_spanning_arborescence(graph, attr="weight")
        return [(u, v) for u, v in tree.edges()]

    def run(self) -> MotherResult:
        """Recovers the model trees.

        Returns
        -------
        MotherResult
            Kurtosis, distances, clusters, trees, and their roots.
        """
        log_block(
            "MoTHer",
            {
                "models": len(self.models),
                "layers": len(self.layer_indices),
                "distance metric": self.config.distance_metric.value,
                "lambda": self.config.lam,
                "cluster threshold": self.config.cluster_threshold,
            },
        )

        kurtosis = self._compute_kurtosis()

        distance_matrix = self._compute_distance_matrix()

        clusters = self._find_clusters(distance_matrix)
        logger.debug(f"{len(clusters)} clusters found")
        for ci, cluster in enumerate(clusters):
            logger.debug(f"Cluster {ci}: {cluster}")

        trees: list[list[tuple[str, str]]] = []
        for cluster in clusters:
            edges = self._build_tree(cluster, distance_matrix, kurtosis)
            trees.append(edges)

        dist_dict = {
            ni: {
                nj: float(distance_matrix[i, j])
                for j, nj in enumerate(self.names)
                if i != j
            }
            for i, ni in enumerate(self.names)
        }

        result = build_result(clusters, trees, kurtosis, dist_dict)
        log_result(result)

        return result
