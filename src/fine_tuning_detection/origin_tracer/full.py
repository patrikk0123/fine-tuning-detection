import logging
from typing import Optional

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    ModelRef,
    TokenInputProvider,
    at_least_float32_tensor,
    check_model_compatibility,
    log_block,
    rank_from_matrix,
    resolve_layers,
    seed_everything,
    timed,
)
from fine_tuning_detection.common.tokens import Encoder
from fine_tuning_detection.common.words import get_words

from .config import OriginTracerConfig, ReconstructionStart
from .layers import DecoderLayerRecorder, LayerCall, get_decoder_layer_parts
from .reconstruction import reconstruct_intermediate_states, residual_mlp
from .result import (
    LayerRanks,
    LayerScores,
    OriginTracerResult,
    build_result,
    log_result,
)
from .tokens import build_token_set

logger = logging.getLogger(__name__)


type LayerStates = dict[int, torch.Tensor]


class FullOriginTracer:
    """Full Origin Tracer variant, with intermediate states reconstruction."""

    base_model: PreTrainedModel
    child_model: PreTrainedModel
    tokenizer: Encoder
    config: OriginTracerConfig
    h: int
    n: int
    num_layers: int
    num_tokens: int
    token_set: list[int]
    base_layers: dict[int, torch.nn.Module]
    child_layers: dict[int, torch.nn.Module]
    traced_layers: list[int]
    model_device: torch.device

    def __init__(
        self,
        child: ModelRef,
        base: ModelRef,
        config: Optional[OriginTracerConfig] = None,
    ) -> None:
        self.base_model, self.tokenizer = base.load()
        self.child_model, _ = child.load()
        if not check_model_compatibility(self.base_model, self.child_model):
            raise ValueError("Models are not compatible!")

        self.config = config or OriginTracerConfig()

        seed_everything(self.config.seed)

        self.h = self.base_model.config.hidden_size
        self.n = self.h // 2
        self.num_layers = self.base_model.config.num_hidden_layers
        self.num_tokens = self.config.num_tokens or self.h

        self.base_layers = resolve_layers(self.base_model, self.config.layers)
        self.child_layers = resolve_layers(self.child_model, self.config.layers)
        self.traced_layers = list(self.base_layers)
        # every tensor has to reach the child on the device the base model produced it on
        self.model_device = self._resolve_model_device()

        self.token_set = build_token_set(
            self.tokenizer,
            get_words(self.config.words_path, self.config.seed),
            self.num_tokens,
        )

    def _resolve_model_device(self) -> torch.device:
        """Return the device both models sit on.

        Returns
        -------
        torch.device
            The shared device.

        Raises
        ------
        ValueError
            Raised when the models sit on different devices.
        """
        base_device = self.base_model.device
        child_device = self.child_model.device
        if base_device != child_device:
            raise ValueError(
                "Base and child models must be on the same device "
                f"[base: {base_device}, child: {child_device}]."
            )
        return base_device

    def _child_layer_output(self, layer_index: int, call: LayerCall) -> torch.Tensor:
        """Run one child layer on the arguments the base layer received."""
        with torch.no_grad():
            return call.replay(self.child_layers[layer_index])

    def _record_base_pass(self, input_ids: torch.Tensor) -> DecoderLayerRecorder:
        """Run the base model over one batch and return what its layers saw."""
        recorder = DecoderLayerRecorder(self.base_model, self.base_layers)
        with recorder, torch.no_grad():
            self.base_model(input_ids, use_cache=False)
        return recorder

    def collect_states(self) -> tuple[LayerStates, LayerStates]:
        """Collect base intermediate states and child layer outputs."""
        base_states: dict[int, list[torch.Tensor]] = {
            index: [] for index in self.traced_layers
        }
        child_outputs: dict[int, list[torch.Tensor]] = {
            index: [] for index in self.traced_layers
        }

        inputs = TokenInputProvider(self.token_set, self.config.batch_size)

        with logging_redirect_tqdm():
            for batch in tqdm(inputs, desc="Phase 1: collecting states"):
                recorder = self._record_base_pass(batch.input_ids.to(self.model_device))

                for index in self.traced_layers:
                    call = recorder.calls[index]
                    intermediate = (
                        call.hidden_states + recorder.attention_outputs[index]
                    )
                    layer_output = self._child_layer_output(index, call)

                    base_states[index].append(
                        at_least_float32_tensor(intermediate.squeeze(1)).cpu()
                    )
                    child_outputs[index].append(
                        at_least_float32_tensor(layer_output.squeeze(1)).cpu()
                    )

        return (
            {index: torch.cat(rows) for index, rows in base_states.items()},
            {index: torch.cat(rows) for index, rows in child_outputs.items()},
        )

    def _reconstruct_layer(
        self, layer_index: int, child_outputs: torch.Tensor, base_states: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Recover the child's intermediate states for one layer."""
        parts = get_decoder_layer_parts(self.base_model, self.base_layers[layer_index])
        forward = residual_mlp(parts)
        initial = (
            base_states.to(self.model_device)
            if self.config.recon_start is ReconstructionStart.base
            else None
        )

        states, relative_residual = reconstruct_intermediate_states(
            forward,
            child_outputs.to(self.model_device),
            steps=self.config.recon_steps,
            lr=self.config.recon_lr,
            tolerance=self.config.recon_tolerance,
            initial=initial,
        )

        return states.cpu(), float(relative_residual.median())

    def _estimate_ranks(
        self, base_states: LayerStates, child_outputs: LayerStates
    ) -> tuple[LayerRanks, LayerScores, LayerScores]:
        """Reconstruct every traced layer and read its rank off the differences.

        Parameters
        ----------
        base_states : LayerStates
            Base intermediate states per layer index.
        child_outputs : LayerStates
            Observed child layer outputs per layer index.

        Returns
        -------
        tuple[LayerRanks, LayerScores, LayerScores]
            Rank, peak drop and reconstruction error for each traced layer.
        """
        layer_ranks: LayerRanks = {}
        layer_peaks: LayerScores = {}
        reconstruction_error: LayerScores = {}

        with logging_redirect_tqdm():
            for index in tqdm(
                self.traced_layers, desc="Phase 2: reconstruction and SVD"
            ):
                child_states, residual = self._reconstruct_layer(
                    index, child_outputs[index], base_states[index]
                )
                differences = list(base_states[index] - child_states)
                rank, peak = rank_from_matrix(
                    differences,
                    self.n,
                    self.config.num_cycles,
                    self.config.min_rank,
                )

                layer_ranks[index] = rank
                layer_peaks[index] = peak
                reconstruction_error[index] = residual

                logger.debug(
                    f"layer {index:>3d}  rank={rank}  peak={peak:.3f}  "
                    f"recon_residual={residual:.2e}"
                )

        return layer_ranks, layer_peaks, reconstruction_error

    def _reconstructed_layers(self, reconstruction_error: LayerScores) -> list[int]:
        """Layers whose MLP inversion converged, all layers when none did."""
        converged = [
            index
            for index, residual in reconstruction_error.items()
            if residual <= self.config.recon_max_error
        ]
        failed = [index for index in reconstruction_error if index not in converged]

        if not converged:
            logger.warning(
                f"MLP inversion did not converge on any of the {len(failed)} layers, using all of them."
            )
            return failed

        if failed:
            logger.warning(
                f"MLP inversion did not converge on {len(failed)} of "
                f"{len(reconstruction_error)} layers {failed}, leaving them out."
            )

        return converged

    @timed
    def run(self) -> OriginTracerResult:
        """Execute the full Origin Tracer process.

        Returns
        -------
        OriginTracerResult
            Rank estimate and details.
        """
        log_block(
            "Origin Tracer [Full]",
            {
                "num_layers": f"{self.num_layers} (tracing {len(self.traced_layers)})",
                "num_tokens": self.num_tokens,
                "num_cycles": self.config.num_cycles,
                "recon_steps": self.config.recon_steps,
                "recon_lr": self.config.recon_lr,
                "recon_start": self.config.recon_start.value,
                "recon_max_error": self.config.recon_max_error,
                "min_rank": self.config.min_rank,
                "aggregation": self.config.layer_aggregation.value,
                "h": self.h,
                "n (= h/2)": self.n,
            },
        )

        base_states, child_outputs = self.collect_states()
        layer_ranks, layer_peaks, reconstruction_error = self._estimate_ranks(
            base_states, child_outputs
        )
        result = build_result(
            layer_ranks,
            layer_peaks,
            self.config.top_layer_fraction,
            self.config.layer_aggregation,
            reconstruction_error,
            candidate_layers=self._reconstructed_layers(reconstruction_error),
        )
        log_result(result)

        return result
