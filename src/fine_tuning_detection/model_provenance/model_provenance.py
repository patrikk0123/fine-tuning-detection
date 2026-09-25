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
from .prompt_selection import select_prompt_indices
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

    def _prompt_pool(self) -> list[str]:
        pool_size = self.config.num_sentences * max(
            1, self.config.candidates_per_prompt
        )
        return get_sentences(self.config.sentences_path, pool_size, self.config.seed)

    def _reference_tokens(
        self, prompts: list[str], cache: Optional[ProvenanceCache]
    ) -> tuple[list[str], ControlTokens]:
        base_tokens = self._load_and_generate_tokens(self.base, prompts, cache)

        control_tokens: ControlTokens = {}
        with logging_redirect_tqdm():
            for control in tqdm(self.controls, desc="Control models"):
                control_tokens[control.name] = self._load_and_generate_tokens(
                    control, prompts, cache
                )

        return base_tokens, control_tokens

    def _select_prompts(
        self, cache: Optional[ProvenanceCache]
    ) -> tuple[list[str], list[str], ControlTokens]:
        pool = self._prompt_pool()
        base_pool, control_pool = self._reference_tokens(pool, cache)

        indices = select_prompt_indices(
            {self.base.name: base_pool, **control_pool},
            self.config.num_sentences,
            self.config.candidates_per_prompt,
            self.config.seed,
        )

        prompts = [pool[index] for index in indices]
        base_tokens = [base_pool[index] for index in indices]
        control_tokens = {
            name: [tokens[index] for index in indices]
            for name, tokens in control_pool.items()
        }

        return prompts, base_tokens, control_tokens

    def run(self) -> ModelProvenanceResult:
        log_block(
            "Model Provenance Testing",
            {
                "candidate": repr(self.candidate.name),
                "base": repr(self.base.name),
                "controls": [c.name for c in self.controls],
                "num_sentences": self.config.num_sentences,
                "candidates_per_prompt": self.config.candidates_per_prompt,
                "alpha": self.config.alpha,
            },
        )

        cache = self._build_cache(self.candidate.dtype)

        prompts, base_tokens, control_tokens = self._select_prompts(cache)
        logger.info(f"{len(prompts)} prompts ready")

        candidate_model, candidate_tokenizer = self.candidate.load()
        candidate_tokens = self._generate_first_tokens(
            candidate_model, candidate_tokenizer, prompts
        )
        del candidate_model, candidate_tokenizer
        free_model_memory()

        result = decide_provenance(
            candidate_tokens, base_tokens, control_tokens, self.config.alpha
        )
        log_result(result)

        return result
