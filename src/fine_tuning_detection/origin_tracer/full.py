import logging
import math
import random
from typing import Iterator, Optional

import numpy as np
import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from fine_tuning_detection.common import (
    LoadKwargs,
    at_least_float32_tensor,
    check_model_compatibility,
    get_layers,
    rank_from_matrix,
    transformers_load_model_pair,
)
from fine_tuning_detection.common.tokens import build_token_set

from .config import OriginTracerConfig
from .layers import DecoderLayerRecorder, LayerCall, get_decoder_layer_parts
from .reconstruction import reconstruct_intermediate_states, residual_mlp
from .result import OriginTracerResult, build_result, log_result

logger = logging.getLogger(__name__)


type LayerStates = dict[int, torch.Tensor]
type LayerRanks = dict[int, int]
type LayerScores = dict[int, float]

# above this residual the inversion failed and the layer's rank is noise
POOR_RECONSTRUCTION_RESIDUAL = 1e-3


class FullOriginTracer:
    """Fast Origin Tracer variant, without intermediate states reconstruction."""

    base_model: PreTrainedModel
    candidate_model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: str
    config: OriginTracerConfig
    h: int
    n: int
    num_layers: int
    num_tokens: int
    token_set: list[int]
    base_layers: list[torch.nn.Module]
    candidate_layers: list[torch.nn.Module]
    traced_layers: list[int]
    model_device: torch.device

    def __init__(
        self,
        base_model: PreTrainedModel,
        candidate_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: str = "cpu",
        config: Optional[OriginTracerConfig] = None,
    ) -> None:
        self.base_model = base_model.eval()
        self.candidate_model = candidate_model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.config = config or OriginTracerConfig()

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        self.h = base_model.config.hidden_size
        self.n = self.h // 2
        self.num_layers = base_model.config.num_hidden_layers
        self.num_tokens = self.config.num_tokens or self.h

        self.base_layers = get_layers(self.base_model)
        self.candidate_layers = get_layers(self.candidate_model)
        self.traced_layers = self.config.layers or list(range(self.num_layers))
        # every tensor has to reach the candidate on the device the base model produced it on
        self.model_device = self._resolve_model_device()

        self.token_set = build_token_set(self.tokenizer, self.num_tokens)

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
        base_device = next(self.base_model.parameters()).device
        candidate_device = next(self.candidate_model.parameters()).device
        if base_device != candidate_device:
            raise ValueError(
                "Base and candidate models must be on the same device "
                f"[base: {base_device}, candidate: {candidate_device}]."
            )
        return base_device

    def _token_batches(self) -> Iterator[torch.Tensor]:
        """Yield the token set as [batch, 1] single-token inputs."""
        for start in range(0, len(self.token_set), self.config.batch_size):
            batch = self.token_set[start : start + self.config.batch_size]
            yield torch.tensor(batch, device=self.model_device).unsqueeze(1)

    def _candidate_layer_output(
        self, layer_index: int, call: LayerCall
    ) -> torch.Tensor:
        """Run one candidate layer on the arguments the base layer received."""
        with torch.no_grad():
            return call.replay(self.candidate_layers[layer_index])

    def _record_base_pass(self, input_ids: torch.Tensor) -> DecoderLayerRecorder:
        """Run the base model over one batch and return what its layers saw."""
        recorder = DecoderLayerRecorder(self.base_model, self.base_layers)
        with recorder, torch.no_grad():
            self.base_model(input_ids, use_cache=False)
        return recorder

    def collect_states(self) -> tuple[LayerStates, LayerStates]:
        """Collect base intermediate states and candidate layer outputs."""
        base_states: dict[int, list[torch.Tensor]] = {
            index: [] for index in self.traced_layers
        }
        candidate_outputs: dict[int, list[torch.Tensor]] = {
            index: [] for index in self.traced_layers
        }

        num_batches = math.ceil(len(self.token_set) / self.config.batch_size)

        with logging_redirect_tqdm():
            for input_ids in tqdm(
                self._token_batches(),
                total=num_batches,
                desc="Phase 1: collecting states",
            ):
                recorder = self._record_base_pass(input_ids)

                for index in self.traced_layers:
                    call = recorder.calls[index]
                    intermediate = (
                        call.hidden_states + recorder.attention_outputs[index]
                    )
                    layer_output = self._candidate_layer_output(index, call)

                    base_states[index].append(
                        at_least_float32_tensor(intermediate.squeeze(1)).cpu()
                    )
                    candidate_outputs[index].append(
                        at_least_float32_tensor(layer_output.squeeze(1)).cpu()
                    )

        return (
            {index: torch.cat(rows) for index, rows in base_states.items()},
            {index: torch.cat(rows) for index, rows in candidate_outputs.items()},
        )

    def _reconstruct_layer(
        self, layer_index: int, candidate_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Recover the candidate's intermediate states for one layer."""
        parts = get_decoder_layer_parts(self.base_model, self.base_layers[layer_index])
        forward = residual_mlp(parts)

        states, relative_residual = reconstruct_intermediate_states(
            forward,
            candidate_outputs.to(self.model_device),
            steps=self.config.recon_steps,
            lr=self.config.recon_lr,
            tolerance=self.config.recon_tolerance,
        )

        return states.cpu(), float(relative_residual.median())

    def _estimate_ranks(
        self, base_states: LayerStates, candidate_outputs: LayerStates
    ) -> tuple[LayerRanks, LayerScores, LayerScores]:
        """Reconstruct every traced layer and read its rank off the differences.

        Parameters
        ----------
        base_states : LayerStates
            Base intermediate states per layer index.
        candidate_outputs : LayerStates
            Observed candidate layer outputs per layer index.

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
                candidate_states, residual = self._reconstruct_layer(
                    index, candidate_outputs[index]
                )
                differences = list(base_states[index] - candidate_states)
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

    def _log_configuration(self) -> None:
        logger.info("=" * 60)
        logger.info("Origin Tracer [Full]")
        logger.info(
            f"  num_layers  = {self.num_layers} (tracing {len(self.traced_layers)})"
        )
        logger.info(f"  num_tokens  = {self.num_tokens}")
        logger.info(f"  num_cycles  = {self.config.num_cycles}")
        logger.info(f"  recon_steps = {self.config.recon_steps}")
        logger.info(f"  recon_lr    = {self.config.recon_lr}")
        logger.info(f"  min_rank    = {self.config.min_rank}")
        logger.info(f"  aggregation = {self.config.layer_aggregation.value}")
        logger.info(f"  h           = {self.h}")
        logger.info(f"  n (= h/2)   = {self.n}")
        logger.info("=" * 60)

    def _warn_on_poor_reconstruction(self, reconstruction_error: LayerScores) -> None:
        poorly_reconstructed = [
            index
            for index, residual in reconstruction_error.items()
            if residual > POOR_RECONSTRUCTION_RESIDUAL
        ]

        if poorly_reconstructed:
            logger.warning(
                f"MLP inversion did not converge well on {len(poorly_reconstructed)} of "
                f"{len(self.traced_layers)} layers {poorly_reconstructed}"
            )

    def run(self) -> OriginTracerResult:
        """Execute the full Origin Tracer process.

        Returns
        -------
        OriginTracerResult
            Rank estimate and details.
        """
        self._log_configuration()

        base_states, candidate_outputs = self.collect_states()
        layer_ranks, layer_peaks, reconstruction_error = self._estimate_ranks(
            base_states, candidate_outputs
        )
        self._warn_on_poor_reconstruction(reconstruction_error)

        result = build_result(
            layer_ranks,
            layer_peaks,
            self.config.top_layer_fraction,
            self.config.layer_aggregation,
            reconstruction_error,
        )
        log_result(result)

        return result


def run_full_origin_tracer(
    base_model_name: str,
    candidate_model_name: str,
    device: str = "cpu",
    load_kwargs: Optional[LoadKwargs] = None,
    config: Optional[OriginTracerConfig] = None,
) -> OriginTracerResult:
    """Load two models and run the full Origin Tracer.

    Parameters
    ----------
    base_model_name : str
        HuggingFace model name or local path for the base model.
    candidate_model_name : str
        HuggingFace model name or local path for the candidate model.
    device : str, optional
        "cuda", "mps", or "cpu", by default "cpu".
    load_kwargs : Optional[LoadKwargs], optional
        Extra kwargs forwarded to AutoModelForCausalLM.from_pretrained, by default None.
    config : Optional[OriginTracerConfig], optional
        Origin Tracer configuration, by default None.

    Returns
    -------
    OriginTracerResult
        Origin Tracer results.

    Raises
    ------
    ValueError
        Raised on model incompatibility.
    """
    base_model, candidate_model, tokenizer = transformers_load_model_pair(
        base_model_name,
        candidate_model_name,
        device=device,
        load_kwargs=load_kwargs,
    )

    if not check_model_compatibility(base_model, candidate_model):
        raise ValueError("Models are not compatible!")

    origin_tracer = FullOriginTracer(
        base_model,
        candidate_model,
        tokenizer,
        device=device,
        config=config,
    )

    return origin_tracer.run()
