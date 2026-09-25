import logging
import random
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)

type ModelTokens = dict[str, list[str]]

type PromptScore = Callable[[dict[str, str], "SelectionState"], float]

COVERAGE_PROBABILITY = 0.25
COVERAGE_ONLY_ROUNDS = 2

WORST_PAIR_BIAS = 15


@dataclass
class SelectionState:
    """What the models answered on the prompts selected so far.

    Attributes
    ----------
    models : list[str]
        The base and the controls.
    answered : dict[str, int]
        How many selected prompts each model answered.
    agreed : dict[tuple[str, str], int]
        How many selected prompts each pair answered the same.
    pairs : list[tuple[str, str]]
        Every pair of two different models.
    """

    models: list[str]
    answered: dict[str, int] = field(default_factory=dict, init=False)
    agreed: dict[tuple[str, str], int] = field(default_factory=dict, init=False)
    pairs: list[tuple[str, str]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.pairs = [(a, b) for a in self.models for b in self.models if a != b]
        self.answered = {model: 0 for model in self.models}
        self.agreed = dict.fromkeys(self.pairs, 0)

    def agreement(self, a: str, b: str) -> float:
        answered = self.answered[a]
        return self.agreed[(a, b)] / answered if answered else 0.0

    def record(self, outputs: dict[str, str]) -> None:
        for model in self.models:
            if outputs[model]:
                self.answered[model] += 1

        for a, b in self.pairs:
            if outputs[a] and outputs[a] == outputs[b]:
                self.agreed[(a, b)] += 1


def coverage_score(outputs: dict[str, str], state: SelectionState) -> float:
    """Favour prompts answered by the models that answer least."""
    most_answered = max(state.answered.values())
    return sum(
        2.0 ** (most_answered - state.answered[model])
        for model in state.models
        if outputs[model]
    )


def separation_score(outputs: dict[str, str], state: SelectionState) -> float:
    """Favour prompts that split the models agreeing the most."""
    worst = max((state.agreement(a, b) for a, b in state.pairs), default=0.0) or 1.0

    return sum(
        2.0 ** (WORST_PAIR_BIAS * state.agreement(a, b) / worst)
        for a, b in state.pairs
        if outputs[a] and outputs[a] != outputs[b]
    )


def select_prompt_indices(
    pool_outputs: ModelTokens,
    num_prompts: int,
    candidates_per_prompt: int,
    seed: int,
) -> list[int]:
    """Pick the prompts that best separate the models.

    Parameters
    ----------
    pool_outputs : ModelTokens
        First token each model produced for every pooled prompt.
    num_prompts : int
        Number of prompts to select in total.
    candidates_per_prompt : int
        Prompts considered per round.
    seed : int
        RNG seed.

    Returns
    -------
    list[int]
        Indices into the pool, in selection order.

    Raises
    ------
    ValueError
        Raised when the pool is too small to select from.
    """
    models = list(pool_outputs)
    pool_size = len(pool_outputs[models[0]])

    required = num_prompts * max(1, candidates_per_prompt)
    if pool_size < required:
        raise ValueError(
            f"Less prompts ({pool_size}) than required ({required}) for pooling of {candidates_per_prompt}"
        )

    if candidates_per_prompt <= 1:
        return list(range(num_prompts))

    # per pooled prompt
    answers = [
        {model: tokens[index] for model, tokens in pool_outputs.items()}
        for index in range(pool_size)
    ]

    rng = random.Random(seed)
    state = SelectionState(models)
    selected: list[int] = []

    for round_index in range(num_prompts):
        start = round_index * candidates_per_prompt
        window = range(start, start + candidates_per_prompt)

        def best_by(score: PromptScore) -> tuple[int, float]:
            index = max(window, key=lambda index: score(answers[index], state))
            return index, score(answers[index], state)

        by_coverage = (
            round_index < COVERAGE_ONLY_ROUNDS or rng.random() < COVERAGE_PROBABILITY
        )

        index, best_score = best_by(coverage_score if by_coverage else separation_score)
        if not by_coverage and best_score <= 0.0:
            index, _ = best_by(coverage_score)

        state.record(answers[index])
        selected.append(index)

    logger.info(f"Selected {len(selected)} prompts")

    return selected
