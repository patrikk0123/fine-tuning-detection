import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ModelProvenanceResult:
    """Model provenance run result.

    Attributes
    ----------
    is_base : bool
        Whether the candidate is judged to be derived from the base.
    base_agreement : float
        Fraction of prompts on which candidate and base output the same first token.
    control_agreements : dict[str, float]
        Fraction of first token output agreement, against each control model.
    p_values : dict[str, float]
        P-value per control, base agreement vs control agreement.
    rejected : dict[str, bool]
        Whether controls were rejected by the statistical test.
    """

    is_base: bool
    base_agreement: float
    control_agreements: dict[str, float]
    p_values: dict[str, float]
    rejected: dict[str, bool]

    def summary(self) -> dict[str, object]:
        return {
            "is_base": self.is_base,
            "base_agreement": self.base_agreement,
            "max_control_agreement": max(self.control_agreements.values(), default=0.0),
        }


def log_result(result: ModelProvenanceResult) -> None:
    logger.info("=" * 30)
    logger.info("Results")
    logger.info(f"  is_base          : {result.is_base}")
    logger.info(f"  agreement_parent : {result.base_agreement:.4f}")

    logger.info("  Control comparisons:")
    for control, agreement in result.control_agreements.items():
        logger.info(f"    {control}")
        logger.info(f"    agreement : {agreement:.4f}")
        logger.info(f"    p-value   : {result.p_values[control]:.4f}")
        logger.info(f"    rejected  : {result.rejected[control]}")
        logger.info("    ---")

    logger.info("=" * 30)
