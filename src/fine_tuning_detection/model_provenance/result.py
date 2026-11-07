import logging
from dataclasses import dataclass

from fine_tuning_detection.common import TimedResult, log_block

logger = logging.getLogger(__name__)


CANDIDATE = "candidate"
BASE = "base"

MIN_DISTINCT_TOKEN_SHARE = 0.10

type ControlTokens = dict[str, list[str]]
type ControlScores = dict[str, float]
type ControlFlags = dict[str, bool]
type ModelScores = dict[str, int]


@dataclass
class ModelProvenanceResult(TimedResult):
    """Model provenance run result.

    Attributes
    ----------
    is_base : bool
        Whether the candidate is judged to be derived from the base.
    base_agreement : float
        Fraction of prompts on which candidate and base output the same first token.
    control_agreements : ControlScores
        Fraction of first token output agreement, against each control model.
    p_values : ControlScores
        P-value per control, base agreement vs control agreement.
    rejected : ControlFlags
        Whether controls were rejected by the statistical test.
    num_prompts : int
        Number of prompts every model was queried on.
    distinct_tokens : ModelScores
        How many different first tokens each model produced.
    """

    is_base: bool
    base_agreement: float
    control_agreements: ControlScores
    p_values: ControlScores
    rejected: ControlFlags
    num_prompts: int
    distinct_tokens: ModelScores

    @property
    def degenerate_models(self) -> list[str]:
        """Models answering with too few distinct tokens."""
        limit = MIN_DISTINCT_TOKEN_SHARE * self.num_prompts
        below = [
            name for name, distinct in self.distinct_tokens.items() if distinct < limit
        ]
        return sorted(below, key=lambda name: self.distinct_tokens[name])


def log_result(result: ModelProvenanceResult) -> None:
    fields: dict[str, object] = {
        "is_base": result.is_base,
        "base agreement": f"{result.base_agreement:.4f}",
    }
    for control, agreement in result.control_agreements.items():
        fields[control] = [
            f"agreement = {agreement:.4f}",
            f"p-value   = {result.p_values[control]:.4f}",
            f"rejected  = {result.rejected[control]}",
        ]
    fields["distinct tokens"] = [
        f"{name} = {distinct}/{result.num_prompts}"
        for name, distinct in result.distinct_tokens.items()
    ]
    log_block("Results", fields)

    if result.degenerate_models:
        logger.warning(
            "Degenerate models: "
            + ", ".join(
                f"{name} ({result.distinct_tokens[name]}/{result.num_prompts} distinct)"
                for name in result.degenerate_models
            )
        )
