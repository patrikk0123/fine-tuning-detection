import logging
from dataclasses import dataclass

from fine_tuning_detection.common import log_block

logger = logging.getLogger(__name__)

type ControlTokens = dict[str, list[str]]
type ControlScores = dict[str, float]
type ControlFlags = dict[str, bool]


@dataclass
class ModelProvenanceResult:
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
    """

    is_base: bool
    base_agreement: float
    control_agreements: ControlScores
    p_values: ControlScores
    rejected: ControlFlags

    def summary(self) -> dict[str, object]:
        return {
            "is_base": self.is_base,
            "base_agreement": self.base_agreement,
            "max_control_agreement": max(self.control_agreements.values(), default=0.0),
        }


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
    log_block("Results", fields)
