import logging
from typing import Optional

import torch
from torch.utils.hooks import RemovableHandle
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    ModelRef,
    TokenInputProvider,
    at_least_float32_tensor,
    check_model_compatibility,
    log_block,
    resolve_layers,
    seed_everything,
    timed,
    value_columns,
    value_projection,
)
from fine_tuning_detection.common.svd import rank_from_matrix
from fine_tuning_detection.common.tokens import Encoder
from fine_tuning_detection.common.words import get_words

from .config import OriginTracerConfig
from .result import (
    LayerRanks,
    LayerScores,
    OriginTracerResult,
    build_result,
    log_result,
)
from .tokens import build_token_set

logger = logging.getLogger(__name__)


type TensorList = list[torch.Tensor]
type LayerRows = dict[int, TensorList]


class FastOriginTracer:
    """
    Fast Origin Tracer variant, without intermediate states reconstruction.
    """

    base_model: PreTrainedModel
    candidate_model: PreTrainedModel
    tokenizer: Encoder
    config: OriginTracerConfig
    h: int
    n: int
    num_layers: int
    num_tokens: int
    token_set: list[int]
    base_layers: dict[int, torch.nn.Module]
    candidate_layers: dict[int, torch.nn.Module]
    traced_layers: list[int]

    def __init__(
        self,
        candidate: ModelRef,
        base: ModelRef,
        config: Optional[OriginTracerConfig] = None,
    ) -> None:
        self.base_model, self.tokenizer = base.load()
        self.candidate_model, _ = candidate.load()
        if not check_model_compatibility(self.base_model, self.candidate_model):
            raise ValueError("Models are not compatible!")

        self.config = config or OriginTracerConfig()

        seed_everything(self.config.seed)

        self.h = self.base_model.config.hidden_size
        self.n = self.h // 2
        self.num_layers = self.base_model.config.num_hidden_layers
        self.num_tokens = self.config.num_tokens or self.h

        self.base_layers = resolve_layers(self.base_model, self.config.layers)
        self.candidate_layers = resolve_layers(self.candidate_model, self.config.layers)
        self.traced_layers = list(self.base_layers)

        self.token_set: list[int] = build_token_set(
            self.tokenizer,
            get_words(self.config.words_path, self.config.seed),
            self.num_tokens,
        )

    def _get_v_proj(self, layer: torch.nn.Module) -> torch.nn.Module:
        return value_projection(self.base_model, layer)

    def collect_states(
        self,
    ) -> tuple[LayerRows, LayerRows]:
        base_layer_states: LayerRows = {i: [] for i in self.traced_layers}
        candidate_layer_states: LayerRows = {i: [] for i in self.traced_layers}

        candidate_model_v_projs = {
            i: self._get_v_proj(layer) for i, layer in self.candidate_layers.items()
        }
        values = value_columns(self.base_model)

        target_dtype = self.candidate_model.dtype
        target_device = self.candidate_model.device

        inputs = TokenInputProvider(self.token_set, batch_size=1)

        with logging_redirect_tqdm():
            for batch in tqdm(inputs, desc="Phase 1: collecting states"):
                input_ids = batch.input_ids.to(self.base_model.device)

                base_model_v_proj_inputs: dict[int, torch.Tensor] = {}
                base_model_v_proj_outputs: dict[int, torch.Tensor] = {}
                hooks: list[RemovableHandle] = []

                for li, layer in self.base_layers.items():

                    def _hook(
                        module: torch.nn.Module,
                        args: tuple[torch.Tensor, ...],
                        output: torch.Tensor | tuple[torch.Tensor, ...],
                        _i: int = li,
                    ) -> None:
                        x = args[0] if args else None
                        if x is not None:
                            base_model_v_proj_inputs[_i] = x.detach().clone()
                        y = output[0] if isinstance(output, (tuple, list)) else output
                        base_model_v_proj_outputs[_i] = y[..., values].detach().clone()

                    hooks.append(self._get_v_proj(layer).register_forward_hook(_hook))

                with torch.no_grad():
                    self.base_model(input_ids, use_cache=False)

                for h in hooks:
                    h.remove()

                with torch.no_grad():
                    for li in self.traced_layers:
                        if li not in base_model_v_proj_inputs:
                            continue

                        x = base_model_v_proj_inputs[li]

                        x_candidate = (
                            x.to(dtype=target_dtype, device=target_device)
                            if x.is_floating_point()
                            else x.to(device=target_device)
                        )

                        y_base = at_least_float32_tensor(
                            base_model_v_proj_outputs[li].squeeze()
                        )
                        y_candidate = at_least_float32_tensor(
                            candidate_model_v_projs[li](x_candidate)[
                                ..., values
                            ].squeeze()
                        )

                        base_layer_states[li].append(y_base)
                        candidate_layer_states[li].append(y_candidate)

        return base_layer_states, candidate_layer_states

    def _rank_for_layer(
        self,
        base_states: TensorList,
        candidate_states: TensorList,
    ) -> tuple[int, float]:
        rows: TensorList = [b - c for b, c in zip(base_states, candidate_states)]
        return rank_from_matrix(
            rows, self.n, self.config.num_cycles, self.config.min_rank
        )

    @timed
    def run(self) -> OriginTracerResult:
        """Execute the fast Origin Tracer process.

        Returns
        -------
        OriginTracerResult
            Rank estimate and details.
        """
        log_block(
            "Origin Tracer [Fast]",
            {
                "num_layers": f"{self.num_layers} (tracing {len(self.traced_layers)})",
                "num_tokens": self.num_tokens,
                "num_cycles": self.config.num_cycles,
                "h": self.h,
                "n (= h/2)": self.n,
            },
        )

        base_layer_states, candidate_layer_states = self.collect_states()

        layer_ranks: LayerRanks = {}
        layer_peaks: LayerScores = {}

        with logging_redirect_tqdm():
            for li in tqdm(self.traced_layers, desc="Phase 2: SVD"):
                if not base_layer_states[li]:
                    layer_ranks[li] = 0
                    layer_peaks[li] = 0.0
                    continue
                rank, peak = self._rank_for_layer(
                    base_layer_states[li], candidate_layer_states[li]
                )
                layer_ranks[li] = rank
                layer_peaks[li] = peak

        result = build_result(
            layer_ranks,
            layer_peaks,
            self.config.top_layer_fraction,
            self.config.layer_aggregation,
        )
        log_result(result)

        return result
