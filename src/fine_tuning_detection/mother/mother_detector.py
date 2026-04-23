import logging
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from fine_tuning_detection.common import LayerSelector, ParameterFilter, get_layers

from .config import DistanceMetric, MotherConfig
from .mother import Mother

logger = logging.getLogger(__name__)


@dataclass
class MotherResult:
    kurtosis: dict[str, float]
    distance_matrix: dict[str, dict[str, float]]
    clusters: list[list[str]]
    trees: list[list[tuple[str, str]]]


def default_parameter_filter(_name: str, param: nn.Parameter) -> bool:
    return param.dim() == 2


class MotherDetector:
    def __init__(
        self,
        models: list[nn.Module],
        names: list[str],
        layer_selector: Optional[LayerSelector] = None,
        parameter_filter: Optional[ParameterFilter] = None,
        config: Optional[MotherConfig] = None,
    ) -> None:
        self.models = [m.eval() for m in models]
        self.names = names
        self.layer_selector = layer_selector or get_layers
        self.parameter_filter = parameter_filter or default_parameter_filter
        self.cfg = config or MotherConfig()

        all_layers = self.layer_selector(self.models[0])
        self.layer_indices = self.cfg.layers or list(range(len(all_layers)))
        self.model_layers = [
            [self.layer_selector(m)[i] for i in self.layer_indices] for m in self.models
        ]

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
                ku = Mother.model_kurtosis(layers_params)
                kurtosis[name] = ku
                logger.info(f"{name}: kurtosis={ku:.2f}")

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

                    if self.cfg.distance_metric == DistanceMetric.l2:
                        layer_distance = Mother.layer_l2_distance(
                            model_a_params, model_b_params
                        )
                    else:
                        layer_distance = Mother.layer_rank_distance(
                            model_a_params, model_b_params
                        )
                    layer_distances.append(layer_distance)

                if self.cfg.distance_metric == DistanceMetric.l2:
                    model_distance = float(np.mean(layer_distances))
                else:
                    model_distance = float(np.sum(layer_distances))

                distance_matrix[i, j] = distance_matrix[j, i] = model_distance
                logger.info(
                    f"  dist({self.names[i]!r}, {self.names[j]!r}) = {model_distance:.6f}"
                )

        return distance_matrix

    def _find_clusters(self, distance_matrix: np.ndarray) -> list[list[str]]:
        if self.cfg.cluster_threshold is None or len(self.names) < 3:
            return [list(self.names)]

        condensed = squareform(distance_matrix, checks=False)
        Z = linkage(condensed, method="average")
        labels = fcluster(Z, t=self.cfg.cluster_threshold, criterion="distance")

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

        adjusted_dist = sub_distance_matrix + self.cfg.lam * mean_distance * T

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
        n = len(self.models)
        logger.info("=" * 30)
        logger.info("MoTHer")
        logger.info(f"  models          = {n}")
        logger.info(f"  layers          = {len(self.layer_indices)}")
        logger.info(f"  distance metric = {self.cfg.distance_metric.value}")
        logger.info(f"  lambda          = {self.cfg.lam}")
        logger.info(f"  cluster thresh  = {self.cfg.cluster_threshold}")
        logger.info("=" * 30)

        kurtosis = self._compute_kurtosis()

        distance_matrix = self._compute_distance_matrix()

        clusters = self._find_clusters(distance_matrix)
        logger.info(f"{len(clusters)} clusters found")
        for ci, cluster in enumerate(clusters):
            logger.info(f"Cluster {ci}: {cluster}")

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

        logger.info("\n" + "=" * 30)
        logger.info("Results")
        logger.info(f"  Clusters : {len(clusters)}")
        for ci, (cluster, tree) in enumerate(zip(clusters, trees)):
            logger.info(f"  Tree {ci} ({len(cluster)} models, {len(tree)} edges):")
            for parent, child in tree:
                kp = kurtosis[parent]
                kc = kurtosis[child]
                logger.info(f"    {parent} -> {child}  (kurtosis: {kp:.1f} → {kc:.1f})")
        logger.info("=" * 30)

        return MotherResult(
            kurtosis=kurtosis,
            distance_matrix=dist_dict,
            clusters=clusters,
            trees=trees,
        )
