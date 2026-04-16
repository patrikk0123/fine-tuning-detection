import logging
import random
from dataclasses import dataclass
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
    compare_proportions_ztest,
    holm_bonferroni,
    transformers_load_model,
)

from .config import ModelProvenanceConfig

logger = logging.getLogger(__name__)


@dataclass
class ModelProvenanceResult:
    is_base: bool
    base_agreement: float
    control_agreements: dict[str, float]
    p_values: dict[str, float]
    rejected: dict[str, bool]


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

    def _generate_prompts(self) -> list[str]:
        sentences = [
            line.rstrip("\n")
            for line in self.cfg.sentences_path.read_text().splitlines()
            if line.strip()
        ]
        random.shuffle(sentences)

        return sentences[: self.cfg.num_sentences]

    def _generate_first_tokens(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        prompts: list[str],
    ) -> list[str]:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        results: list[str] = []
        batch_size = self.cfg.batch_size

        with logging_redirect_tqdm():
            for start in tqdm(
                range(0, len(prompts), batch_size), desc="  batches", leave=False
            ):
                batch = prompts[start : start + batch_size]
                encoding = tokenizer(
                    batch,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

                with torch.no_grad():
                    logits = model(**encoding).logits  # [B, seq, vocab]

                attention_mask = encoding.attention_mask  # [B, seq]
                last_positions = (
                    attention_mask.size(1)
                    - 1
                    - attention_mask.flip(dims=[1]).argmax(dim=1)
                )  # [B]
                batch_indices = torch.arange(logits.size(0), device=logits.device)
                next_token_logits = logits[batch_indices, last_positions]  # [B, vocab]
                predicted_ids = next_token_logits.argmax(dim=-1).tolist()
                decoded: list[str] = [
                    str(tokenizer.decode([tok_id])).strip() for tok_id in predicted_ids
                ]
                results.extend(decoded)

        return results

    def _load_and_generate_tokens(
        self, model_name: str, prompts: list[str]
    ) -> list[str]:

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

        return tokens

    @staticmethod
    def _compute_agreement(
        tokens_a: list[str], tokens_b: list[str]
    ) -> tuple[float, int]:
        hits: int = sum(a == b for a, b in zip(tokens_a, tokens_b))
        return hits / len(tokens_a), hits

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

        base_agreement, base_hits = self._compute_agreement(
            candidate_tokens, base_tokens
        )

        control_agreements: dict[str, float] = {}
        p_values: dict[str, float] = {}

        with logging_redirect_tqdm():
            for control_name in tqdm(self.control_model_names, desc="Control models"):
                control_tokens = self._load_and_generate_tokens(control_name, prompts)
                control_agreement, control_hits = self._compute_agreement(
                    candidate_tokens, control_tokens
                )

                control_agreements[control_name] = control_agreement
                p_values[control_name] = compare_proportions_ztest(
                    base_hits, control_hits, len(prompts)
                )

        rejected_list = holm_bonferroni(list(p_values.values()), self.cfg.alpha)
        rejected = dict(zip(p_values.keys(), rejected_list))
        is_base = all(rejected_list)

        logger.info("\n" + "=" * 30)
        logger.info("Results")
        logger.info(f"  is_base        : {is_base}")
        logger.info(f"  agreement_parent : {base_agreement:.4f}")

        logger.info("  Control comparisons:")
        for control, control_agreement in control_agreements.items():
            p_val = p_values[control]
            control_rejected = rejected[control]
            logger.info(f"    {control}")
            logger.info(f"    agreement : {control_agreement}")
            logger.info(f"    p-value   : {p_val:.4f}")
            logger.info(f"    rejected  : {control_rejected}")
            logger.info(f"    ---")

        logger.info("=" * 30)

        return ModelProvenanceResult(
            is_base,
            base_agreement,
            control_agreements,
            p_values,
            rejected,
        )
