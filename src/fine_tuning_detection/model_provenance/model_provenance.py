import logging
import random
from typing import Optional

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from fine_tuning_detection.common import (
    LoadKwargs,
    transformers_load_model,
)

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


def cache_fingerprint(load_kwargs: Optional[LoadKwargs]) -> str:
    dtype = (load_kwargs or {}).get("dtype", torch.float32)
    return f"v{TOKEN_SCHEMA_VERSION}|pad={PADDING_SIDE}|dtype={dtype}"


class ModelProvenanceTester:
    def __init__(
        self,
        candidate_model: PreTrainedModel,
        candidate_tokenizer: PreTrainedTokenizerBase,
        base_model_name: str,
        control_model_names: list[str],
        device: str = "cpu",
        load_kwargs: Optional[LoadKwargs] = None,
        config: Optional[ModelProvenanceConfig] = None,
    ) -> None:
        self.candidate_model = candidate_model.eval()
        self.candidate_tokenizer = candidate_tokenizer
        self.base_model_name = base_model_name
        self.control_model_names = control_model_names
        self.device = device
        self.load_kwargs = load_kwargs
        self.cfg = config or ModelProvenanceConfig()

        random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        self._cache: Optional[ProvenanceCache] = (
            ProvenanceCache(self.cfg.cache_dir, cache_fingerprint(self.load_kwargs))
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
        tokenizer: PreTrainedTokenizerBase,
        prompts: list[str],
    ) -> list[str]:
        return generate_first_tokens(model, tokenizer, prompts, self.cfg.batch_size)

    def _load_and_generate_tokens(
        self, model_name: str, prompts: list[str]
    ) -> list[str]:
        if self._cache:
            cached = self._cache.load(model_name, prompts)
            if cached is not None:
                return cached

        model, tokenizer = transformers_load_model(
            model_name, device=self.device, load_kwargs=self.load_kwargs
        )
        model = model.eval()

        tokens = self._generate_first_tokens(model, tokenizer, prompts)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        if self._cache:
            self._cache.save(model_name, prompts, tokens)

        return tokens

    def run(self) -> ModelProvenanceResult:
        logger.info("=" * 30)
        logger.info("Model Provenance Testing")
        logger.info(f"  device        = {self.device}")
        logger.info(f"  num_sentences = {self.cfg.num_sentences}")
        logger.info(f"  alpha         = {self.cfg.alpha}")
        logger.info("=" * 30)

        prompts = self._generate_prompts()
        logger.info(f"{len(prompts)} prompts ready")

        candidate_tokens = self._generate_first_tokens(
            self.candidate_model, self.candidate_tokenizer, prompts
        )

        base_tokens = self._load_and_generate_tokens(self.base_model_name, prompts)

        control_tokens: dict[str, list[str]] = {}
        with logging_redirect_tqdm():
            for control_name in tqdm(self.control_model_names, desc="Control models"):
                control_tokens[control_name] = self._load_and_generate_tokens(
                    control_name, prompts
                )

        result = decide_provenance(
            candidate_tokens, base_tokens, control_tokens, self.cfg.alpha
        )
        log_result(result)

        return result
