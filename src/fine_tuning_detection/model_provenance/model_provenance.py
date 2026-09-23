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
    context_length,
    free_model_memory,
    get_sentences,
    log_block,
    seed_everything,
)
from fine_tuning_detection.common.tokens import Tokenizer

from .cache import ProvenanceCache
from .config import ModelProvenanceConfig
from .decision import decide_provenance
from .result import ControlTokens, ModelProvenanceResult, log_result
from .tokens import TOKEN_SCHEMA_VERSION, generate_first_tokens

logger = logging.getLogger(__name__)


def cache_fingerprint(dtype: torch.dtype) -> str:
    return f"v{TOKEN_SCHEMA_VERSION}|pad={PADDING_SIDE}|dtype={dtype}"


class ModelProvenanceTester:
    candidate: ModelRef
    base: ModelRef
    controls: list[ModelRef]
    config: ModelProvenanceConfig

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

    def _build_cache(self, dtype: torch.dtype) -> Optional[ProvenanceCache]:
        if not self.config.cache_dir:
            return None
        return ProvenanceCache(self.config.cache_dir, cache_fingerprint(dtype))

    def _generate_first_tokens(
        self,
        model: PreTrainedModel,
        tokenizer: Tokenizer,
        prompts: list[str],
    ) -> list[str]:
        inputs = TextInputProvider(
            prompts, tokenizer, self.config.batch_size, context_length(model)
        )
        return generate_first_tokens(model, inputs)

    def _load_and_generate_tokens(
        self, ref: ModelRef, prompts: list[str], cache: Optional[ProvenanceCache]
    ) -> list[str]:
        if cache:
            cached = cache.load(ref.name, prompts)
            if cached is not None:
                return cached

        model, tokenizer = ref.load()

        tokens = self._generate_first_tokens(model, tokenizer, prompts)

        del model, tokenizer
        free_model_memory()

        if cache:
            cache.save(ref.name, prompts, tokens)

        return tokens

    def run(self) -> ModelProvenanceResult:
        log_block(
            "Model Provenance Testing",
            {
                "candidate": repr(self.candidate.name),
                "base": repr(self.base.name),
                "controls": [c.name for c in self.controls],
                "num_sentences": self.config.num_sentences,
                "alpha": self.config.alpha,
            },
        )

        prompts = get_sentences(
            self.config.sentences_path, self.config.num_sentences, self.config.seed
        )
        logger.info(f"{len(prompts)} prompts ready")

        candidate_model, candidate_tokenizer = self.candidate.load()
        cache = self._build_cache(candidate_model.dtype)
        candidate_tokens = self._generate_first_tokens(
            candidate_model, candidate_tokenizer, prompts
        )
        del candidate_model, candidate_tokenizer
        free_model_memory()

        base_tokens = self._load_and_generate_tokens(self.base, prompts, cache)

        control_tokens: ControlTokens = {}
        with logging_redirect_tqdm():
            for control in tqdm(self.controls, desc="Control models"):
                control_tokens[control.name] = self._load_and_generate_tokens(
                    control, prompts, cache
                )

        result = decide_provenance(
            candidate_tokens, base_tokens, control_tokens, self.config.alpha
        )
        log_result(result)

        return result
