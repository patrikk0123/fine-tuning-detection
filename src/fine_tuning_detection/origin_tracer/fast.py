import logging
import random
from typing import Optional

import numpy as np
import torch
from torch.utils.hooks import RemovableHandle
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from fine_tuning_detection.common import (
    LoadKwargs,
    check_model_compatibility,
    transformers_load_model_pair,
)
from fine_tuning_detection.common.svd import rank_from_matrix
from fine_tuning_detection.common.tokens import build_token_set

from . import OriginTracerConfig

logger = logging.getLogger(__name__)


type TensorList = list[torch.Tensor]
type LayerStates = dict[int, TensorList]


class FastOriginTracer:
    """
    Fast Origin Tracer variant, without intermediate states reconstruction.

    For each single-token input x and each layer i:
      Y_base[i]  = v_proj_base_i( norm(x_i) )
      Y_cand[i]  = v_proj_cand_i( norm(x_i) )   ← same input, candidate weights

    rank( Y_base − Y_cand ) = rank( norm(x)·BA ) ≤ s  →  LoRA rank s.
    """

    base_model: PreTrainedModel
    candidate_model: PreTrainedModel
    tokenize: PreTrainedTokenizerBase
    device: str
    config: OriginTracerConfig
    h: int
    n: int
    num_layers: int
    num_tokens: int
    token_set: list[int]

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

        self.token_set: list[int] = build_token_set(self.tokenizer, self.num_tokens)

    def _layers(self, model: PreTrainedModel) -> torch.nn.ModuleList:
        return model.model.layers

    def _get_v_proj(self, model: PreTrainedModel, layer_idx: int) -> torch.nn.Linear:
        layer = self._layers(model)[layer_idx]
        return layer.self_attn.v_proj  # type: ignore[attr-defined]

    def collect_states(
        self,
    ) -> tuple[LayerStates, LayerStates]:
        base_layer_states: LayerStates = {i: [] for i in range(self.num_layers)}
        candidate_layer_states: LayerStates = {i: [] for i in range(self.num_layers)}

        candidate_model_v_projs = [
            self._get_v_proj(self.candidate_model, i) for i in range(self.num_layers)
        ]

        target_dtype = next(candidate_model_v_projs[0].parameters()).dtype
        target_device = next(candidate_model_v_projs[0].parameters()).device

        with logging_redirect_tqdm():
            for token_id in tqdm(self.token_set, desc="Phase 1: collecting states"):
                input_ids = torch.tensor([[token_id]], device=self.device)

                base_model_v_proj_inputs: dict[int, torch.Tensor] = {}
                base_model_v_proj_outputs: dict[int, torch.Tensor] = {}
                hooks: list[RemovableHandle] = []

                for li in range(self.num_layers):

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
                        base_model_v_proj_outputs[_i] = y.detach().clone()

                    hooks.append(
                        self._get_v_proj(self.base_model, li).register_forward_hook(
                            _hook
                        )
                    )

                with torch.no_grad():
                    self.base_model(input_ids, use_cache=False)

                for h in hooks:
                    h.remove()

                with torch.no_grad():
                    for li in range(self.num_layers):
                        if li not in base_model_v_proj_inputs:
                            continue

                        x = base_model_v_proj_inputs[li]

                        x_candidate = (
                            x.to(dtype=target_dtype, device=target_device)
                            if x.is_floating_point()
                            else x.to(device=target_device)
                        )

                        y_base = base_model_v_proj_outputs[li].squeeze().float()
                        y_candidate = (
                            candidate_model_v_projs[li](x_candidate).squeeze().float()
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
        return rank_from_matrix(rows, self.n, self.config.num_cycles)

    def run(self) -> dict:
        """Execute the fast Origin Tracer process.

        Returns
        -------
        dict
          estimated_rank - final LoRA rank estimate
          layer_ranks - {layer_idx: rank}
          layer_peaks - {layer_idx: peak_log_ratio}
          top_layers - [(layer_idx, rank)] for top layers
          rank_variation - max−min rank over top layers
        """
        logger.info("=" * 60)
        logger.info("Origin Tracer [Fast] (arXiv:2505.19466)")
        logger.info(f"  num_layers  = {self.num_layers}")
        logger.info(f"  num_tokens  = {self.num_tokens}")
        logger.info(f"  num_cycles  = {self.config.num_cycles}")
        logger.info(f"  h  = {self.h}")
        logger.info(f"  n (= h/2)   = {self.n}")
        logger.info("=" * 60)

        base_layer_states, candidate_layer_states = self.collect_states()

        layer_ranks: dict[int, int] = {}
        layer_peaks: dict[int, float] = {}

        with logging_redirect_tqdm():
            for li in tqdm(range(self.num_layers), desc="Phase 2: SVD"):
                if not base_layer_states[li]:
                    layer_ranks[li] = 0
                    layer_peaks[li] = 0.0
                    continue
                rank, peak = self._rank_for_layer(
                    base_layer_states[li], candidate_layer_states[li]
                )
                layer_ranks[li] = rank
                layer_peaks[li] = peak

        n_top = max(1, int(self.num_layers * self.config.top_layer_fraction))
        sorted_peak = sorted(layer_peaks.items(), key=lambda kv: kv[1], reverse=True)
        top_layers = [(li, layer_ranks[li]) for li, _ in sorted_peak[:n_top]]
        top_ranks = [r for _, r in top_layers]

        final_rank = min(top_ranks)
        variation = max(top_ranks) - min(top_ranks)

        results = {
            "estimated_rank": final_rank,
            "layer_ranks": layer_ranks,
            "layer_peaks": layer_peaks,
            "top_layers": top_layers,
            "rank_variation": variation,
        }

        logger.info("\n" + "=" * 60)
        logger.info("Results")
        logger.info(f"  Estimated LoRA rank : {final_rank}  ±{variation}")
        logger.info(
            f"  Top {n_top} layers by signal:\n"
            + "\n".join(f"    layer {li:>3d}  rank={r}" for li, r in top_layers)
        )
        logger.info("=" * 60)

        return results


def run_fast_origin_tracer(
    base_model_name: str,
    candidate_model_name: str,
    device: str = "cpu",
    load_kwargs: Optional[LoadKwargs] = None,
    config: Optional[OriginTracerConfig] = None,
) -> dict:
    """Load two models and run fast Origin Tracer.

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
    dict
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

    origin_tracer = FastOriginTracer(
        base_model,
        candidate_model,
        tokenizer,
        device=device,
        config=config,
    )

    return origin_tracer.run()
