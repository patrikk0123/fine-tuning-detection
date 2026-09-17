import logging
from typing import Optional

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import PreTrainedModel

from fine_tuning_detection.common import (
    PADDING_SIDE,
    ModelRef,
    TextInputProvider,
    free_model_memory,
    get_sentences,
    seed_everything,
)
from fine_tuning_detection.common.tokens import Tokenizer

from .cache import ProvenanceCache
from .config import ModelProvenanceConfig
from .decision import decide_provenance
from .result import ModelProvenanceResult, log_result
from .tokens import TOKEN_SCHEMA_VERSION, generate_first_tokens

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
        self.config = config or ModelProvenanceConfig()

        seed_everything(self.config.seed)

        self.candidate_model, self.candidate_tokenizer = candidate.load()
        dtype = self.candidate_model.dtype
        self._cache: Optional[ProvenanceCache] = (
            ProvenanceCache(self.config.cache_dir, cache_fingerprint(dtype))
            if self.config.cache_dir
            else None
        )

    def _generate_prompts(self) -> list[str]:
        return get_sentences(
            self.config.sentences_path, self.config.num_sentences, self.config.seed
        )

    def _generate_first_tokens(
        self,
        model: PreTrainedModel,
        tokenizer: Tokenizer,
        prompts: list[str],
    ) -> list[str]:
        inputs = TextInputProvider(prompts, tokenizer, self.config.batch_size)
        return generate_first_tokens(model, inputs)

    def _load_and_generate_tokens(self, ref: ModelRef, prompts: list[str]) -> list[str]:
        if self._cache:
            cached = self._cache.load(ref.name, prompts)
            if cached is not None:
                return cached

        model, tokenizer = ref.load()

        tokens = self._generate_first_tokens(model, tokenizer, prompts)

        del model, tokenizer
        free_model_memory()

        if self._cache:
            self._cache.save(ref.name, prompts, tokens)

        return tokens

    def run(self) -> ModelProvenanceResult:
        logger.info("=" * 30)
        logger.info("Model Provenance Testing")
        logger.info(f"  candidate     = {self.candidate.name!r}")
        logger.info(f"  base          = {self.base.name!r}")
        logger.info(f"  controls      = {[c.name for c in self.controls]}")
        logger.info(f"  num_sentences = {self.config.num_sentences}")
        logger.info(f"  alpha         = {self.config.alpha}")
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
            candidate_tokens, base_tokens, control_tokens, self.config.alpha
        )
        log_result(result)

        return result
