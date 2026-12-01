import logging
from typing import Optional

import torch
from torch import nn
from tqdm import tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    ForwardHook,
    LayerOutput,
    ModelRef,
    TextInputProvider,
    check_model_compatibility,
    context_length,
    default_activation_extractor,
    get_sentences,
    log_block,
    resolve_layers,
    seed_everything,
    timed,
)
from fine_tuning_detection.common.tokens import Tokenizer

from .cka import linear_cka
from .config import SimilarityConfig
from .result import LayerScores, SimilarityResult, build_result, log_result

logger = logging.getLogger(__name__)

type LayerStates = dict[int, torch.Tensor]


class Similarity:
    """CKA similarity of two models' activations on the same sentences."""

    child_model: PreTrainedModel
    base_model: PreTrainedModel
    tokenizer: Tokenizer
    config: SimilarityConfig
    base_layers: dict[int, nn.Module]
    child_layers: dict[int, nn.Module]
    inputs: TextInputProvider

    def __init__(
        self,
        child: ModelRef,
        base: ModelRef,
        config: Optional[SimilarityConfig] = None,
    ) -> None:
        self.base_model, self.tokenizer = base.load()
        self.child_model, _ = child.load()
        # for CKA, the widths may differ
        if not check_model_compatibility(
            self.base_model, self.child_model, same_hidden_size=False
        ):
            raise ValueError("Models are not compatible!")

        self.config = config or SimilarityConfig()
        seed_everything(self.config.seed)

        self.base_layers = resolve_layers(self.base_model, self.config.layers)
        self.child_layers = resolve_layers(self.child_model, self.config.layers)
        self.inputs = TextInputProvider(
            get_sentences(
                self.config.sentences_path, self.config.num_sentences, self.config.seed
            ),
            self.tokenizer,
            self.config.batch_size,
            self._shared_context_length(),
        )

    def _shared_context_length(self) -> Optional[int]:
        lengths = [
            length
            for length in (
                context_length(self.base_model),
                context_length(self.child_model),
            )
            if length is not None
        ]
        return min(lengths, default=None)

    @staticmethod
    def _activation_hook(index: int, outputs: dict[int, LayerOutput]) -> ForwardHook:
        def hook(_module: nn.Module, _args: tuple, output: LayerOutput) -> None:
            outputs[index] = output

        return hook

    def _collect_activations(
        self, model: PreTrainedModel, layers: dict[int, nn.Module], label: str
    ) -> LayerStates:
        outputs: dict[int, LayerOutput] = {}
        states: dict[int, list[torch.Tensor]] = {index: [] for index in layers}
        handles = [
            layer.register_forward_hook(self._activation_hook(index, outputs))
            for index, layer in layers.items()
        ]

        try:
            for batch in tqdm(self.inputs, desc=f"{label} activations"):
                batch = batch.to(model.device)
                with torch.no_grad():
                    model(batch.input_ids, attention_mask=batch.attention_mask)

                for index, output in outputs.items():
                    pooled = default_activation_extractor(output, batch.attention_mask)
                    states[index].append(pooled)
        finally:
            for handle in handles:
                handle.remove()

        return {index: torch.cat(batches) for index, batches in states.items()}

    @timed
    def run(self) -> SimilarityResult:
        """Runs the comparison.

        Returns
        -------
        SimilarityResult
            Mean, minimum and per-layer CKA.
        """
        log_block(
            "Similarity [CKA]",
            {
                "layers": len(self.base_layers),
                "sentences": len(self.inputs.texts),
                "batch size": self.config.batch_size,
            },
        )

        base_states = self._collect_activations(
            self.base_model, self.base_layers, "base"
        )
        child_states = self._collect_activations(
            self.child_model, self.child_layers, "child"
        )

        layer_similarities: LayerScores = {
            index: linear_cka(base_states[index], child_states[index])
            for index in self.base_layers
        }

        result = build_result(layer_similarities)
        log_result(result)

        return result
