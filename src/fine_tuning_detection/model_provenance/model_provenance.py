import logging
import random
from typing import Optional

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import ModelRef
from fine_tuning_detection.common.tokens import Tokenizer

from .cache import ProvenanceCache
from .config import ModelProvenanceConfig
from .decision import decide_provenance
from .result import ModelProvenanceResult, log_result
from .tokens import (
    PADDING_SIDE,
    TOKEN_SCHEMA_VERSION,
    generate_first_tokens,
    load_prompts,
)

logger = logging.getLogger(__name__)


def cache_fingerprint(dtype: torch.dtype) -> str:
    return f"v{TOKEN_SCHEMA_VERSION}|pad={PADDING_SIDE}|dtype={dtype}"


class ModelProvenanceTester:
    def __init__(
        self,
        candidate: ModelRef,
        base: ModelRef,
        controls: list[ModelRef],
        config: Optional[ModelProvenanceConfig] = None,
    ) -> None:
        self.candidate = candidate
        self.base = base
        self.controls = controls
        self.cfg = config or ModelProvenanceConfig()

        random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        candidate_model, self.candidate_tokenizer = candidate.load()
        self.candidate_model = candidate_model.eval()
        dtype = self.candidate_model.dtype
        self._cache: Optional[ProvenanceCache] = (
            ProvenanceCache(self.cfg.cache_dir, cache_fingerprint(dtype))
            if self.cfg.cache_dir
            else None
        )

    def _generate_prompts(self) -> list[str]:
        return load_prompts(
            self.cfg.sentences_path, self.cfg.num_sentences, self.cfg.seed
        )

    def _generate_first_tokens(
        self,
        model: PreTrainedModel,
        tokenizer: Tokenizer,
        prompts: list[str],
    ) -> list[str]:
        return generate_first_tokens(model, tokenizer, prompts, self.cfg.batch_size)

    def _load_and_generate_tokens(self, ref: ModelRef, prompts: list[str]) -> list[str]:
        if self._cache:
            cached = self._cache.load(ref.name, prompts)
            if cached is not None:
                return cached

        model, tokenizer = ref.load()
        model = model.eval()

        tokens = self._generate_first_tokens(model, tokenizer, prompts)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        if self._cache:
            self._cache.save(ref.name, prompts, tokens)

        return tokens

    def run(self) -> ModelProvenanceResult:
        logger.info("=" * 30)
        logger.info("Model Provenance Testing")
        logger.info(f"  candidate     = {self.candidate.name!r}")
        logger.info(f"  base          = {self.base.name!r}")
        logger.info(f"  controls      = {[c.name for c in self.controls]}")
        logger.info(f"  num_sentences = {self.cfg.num_sentences}")
        logger.info(f"  alpha         = {self.cfg.alpha}")
        logger.info("=" * 30)

        prompts = self._generate_prompts()
        logger.info(f"{len(prompts)} prompts ready")

        candidate_tokens = self._generate_first_tokens(
            self.candidate_model, self.candidate_tokenizer, prompts
        )

        base_tokens = self._load_and_generate_tokens(self.base, prompts)

        control_tokens: dict[str, list[str]] = {}
        with logging_redirect_tqdm():
            for control in tqdm(self.controls, desc="Control models"):
                control_tokens[control.name] = self._load_and_generate_tokens(
                    control, prompts
                )

        result = decide_provenance(
            candidate_tokens, base_tokens, control_tokens, self.cfg.alpha
        )
        log_result(result)

        return result
