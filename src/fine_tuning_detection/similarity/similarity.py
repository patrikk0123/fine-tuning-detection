import logging
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from fine_tuning_detection.common import (
    ActivationExtractor,
    Batch,
    InputProvider,
    LayerOutput,
    LayerSelector,
    default_activation_extractor,
    get_layers,
)

from .cka import Cka
from .config import SimilarityConfig

logger = logging.getLogger(__name__)


class Similarity:
    def __init__(
        self,
        base_model: nn.Module,
        candidate_model: nn.Module,
        input_provider: InputProvider,
        layer_selector: Optional[LayerSelector] = None,
        activation_extractor: Optional[ActivationExtractor] = None,
        device: str = "cpu",
        config: Optional[SimilarityConfig] = None,
    ) -> None:
        self.base = base_model.eval()
        self.candidate = candidate_model.eval()
        self.input_provider = input_provider
        self.layer_selector = layer_selector or get_layers
        self.activation_extractor = activation_extractor or default_activation_extractor
        self.device = device
        self.cfg = config or SimilarityConfig()

        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        all_base_layers = self.layer_selector(self.base)
        self.layer_indices = self.cfg.layers or list(range(len(all_base_layers)))
        self.base_layers = [all_base_layers[i] for i in self.layer_indices]
        self.candidate_layers = [
            self.layer_selector(self.candidate)[i] for i in self.layer_indices
        ]

    def _collect_hidden_states(
        self,
        model: nn.Module,
        layers: list[nn.Module],
        label: str,
    ) -> dict[int, torch.Tensor]:
        layer_outputs: dict[int, torch.Tensor] = {}
        hooks = []

        batch: Batch = self.input_provider.get_batch()
        input_ids = batch.input_ids.to(self.device)
        attention_mask = batch.attention_mask.to(self.device)

        for li, module in zip(self.layer_indices, layers):

            def _hook(
                _module: nn.Module,
                _args: tuple,
                output: LayerOutput,
                _li: int = li,
            ) -> None:
                layer_outputs[_li] = self.activation_extractor(output, attention_mask)

            hooks.append(module.register_forward_hook(_hook))

        logger.info(f"Collecting {label} activations...")
        with torch.no_grad():
            model(input_ids, attention_mask=attention_mask)

        for h in hooks:
            h.remove()

        return layer_outputs

    def run(self) -> dict:
        logger.info("=" * 30)
        logger.info("CKA Similarity")
        logger.info(f"  device      = {self.device}")
        logger.info(f"  layers      = {len(self.layer_indices)}")
        logger.info("=" * 30)

        base_states = self._collect_hidden_states(self.base, self.base_layers, "base")
        candidate_states = self._collect_hidden_states(
            self.candidate, self.candidate_layers, "candidate"
        )

        cka = Cka()
        layer_cka: dict[int, float] = {}

        for li in tqdm(self.layer_indices, desc="CKA per layer"):
            score = cka.linear_CKA(base_states[li], candidate_states[li])
            layer_cka[li] = score
            logger.info(f"Layer {li:>3d}  CKA={score:.4f}")

        scores = list(layer_cka.values())
        mean_cka = float(np.mean(scores))
        min_cka = float(np.min(scores))

        results = {
            "layer_cka": layer_cka,
            "mean_cka": mean_cka,
            "min_cka": min_cka,
        }

        logger.info("\n" + "=" * 30)
        logger.info("Results")
        logger.info(f"  Mean CKA  : {mean_cka:.4f}")
        logger.info(f"  Min  CKA  : {min_cka:.4f}")
        logger.info("=" * 30)

        return results
