from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from mashumaro.codecs.yaml import yaml_decode


class Kind(str, Enum):
    """Model or adapter.

    model   : full weights
    adapter : a LoRA adapter
    """

    model = "model"
    adapter = "adapter"


class Tier(str, Enum):
    """How memory/time heavy a pair is to run.

    short : minutes on a basic machine
    long  : hours on a basic machine
    large : requires a great amount of RAM
    """

    short = "short"
    long = "long"
    large = "large"


@dataclass(frozen=True)
class Model:
    """A HuggingFace repo at a revision.

    Attributes
    ----------
    repo : str
        HuggingFace repo id.
    revision : str
        Model commit hash.
    kind : Kind
        Model or adapter.
    arch : str
        Model type.
    base : Optional[str]
        The model an adapter was trained on. Adapters only.
    unrelated : list[str]
        Repos not related to this one (controls).
    """

    repo: str
    revision: str
    kind: Kind
    arch: str
    base: Optional[str] = None
    unrelated: list[str] = field(default_factory=list)


class Expectation(str, Enum):
    """What Origin Tracer should find.

    exact     : the LoRA rank
    double    : twice the LoRA rank
    undefined : the method breaks
    """

    exact = "exact"
    double = "double"
    undefined = "undefined"


@dataclass(frozen=True)
class Expect:
    """What Origin Tracer variant should find.

    Attributes
    ----------
    fast : Expectation
        Fast variant.
    full : Expectation
        Full variant.
    """

    fast: Expectation = Expectation.exact
    full: Expectation = Expectation.exact


@dataclass(frozen=True)
class OriginTracerEntry:
    """Dataset pair for Origin Tracer.

    Attributes
    ----------
    candidate : str
        Candidate model repo.
    base : str
        Base model repo.
    rank : int
        LoRA rank.
    tier : Tier
        Memory/time heaviness.
    expect : Expect
        What should be found.
    note : Optional[str]
        Note.
    """

    candidate: str
    base: str
    rank: int
    tier: Tier
    expect: Expect = field(default_factory=Expect)
    note: Optional[str] = None

    def expected_rank(self, expectation: Expectation) -> Optional[int]:
        if expectation is Expectation.exact:
            return self.rank
        if expectation is Expectation.double:
            return 2 * self.rank
        return None


@dataclass(frozen=True)
class ModelProvenanceEntry:
    """Dataset pair for Model Provenance Testing.

    Attributes
    ----------
    candidate : str
        Candidate model repo.
    base : str
        Base model repo.
    derived : bool
        Whether they are related.
    tier : Tier
        Memory/time heaviness.
    note : Optional[str]
        Note.
    """

    candidate: str
    base: str
    derived: bool
    tier: Tier
    note: Optional[str] = None


@dataclass(frozen=True)
class SimilarityEntry:
    """Dataset pair for Model Similarity.

    Attributes
    ----------
    candidate : str
        Candidate model repo.
    base : str
        Claimed base model repo.
    derived : bool
        Whether they are related.
    tier : Tier
        Memory/time heaviness.
    note : Optional[str]
        Note.
    """

    candidate: str
    base: str
    derived: bool
    tier: Tier
    note: Optional[str] = None


@dataclass(frozen=True)
class Dataset:
    """The models dataset.

    Attributes
    ----------
    models : list[Model]
        Every repo once.
    origin_tracer : list[OriginTracerEntry]
        Origin Tracer pairs.
    model_provenance : list[ModelProvenanceEntry]
        Model Provenance Testing pairs.
    model_similarity : list[SimilarityEntry]
        Model Similarity pairs.
    """

    models: list[Model]
    origin_tracer: list[OriginTracerEntry]
    model_provenance: list[ModelProvenanceEntry]
    model_similarity: list[SimilarityEntry]

    def __post_init__(self) -> None:
        """Checks that every referenced repo is listed under models.

        Raises
        ------
        ValueError
            Raised when a candidate, base or unrelated repo is missing, or an adapter has no base.
        """
        entries = self.origin_tracer + self.model_provenance + self.model_similarity
        referenced = (
            {e.candidate for e in entries}
            | {e.base for e in entries}
            | {m.base for m in self.models if m.base}
            | {u for m in self.models for u in m.unrelated}
        )
        missing = sorted(referenced - {m.repo for m in self.models})
        if missing:
            raise ValueError(f"Referenced but not listed under models: {missing}")
        baseless = [
            m.repo for m in self.models if m.kind is Kind.adapter and not m.base
        ]
        if baseless:
            raise ValueError(f"Adapters without a base: {baseless}")

    def model(self, repo: str) -> Model:
        """Looks up a repo.

        Parameters
        ----------
        repo : str
            HuggingFace repo id.

        Returns
        -------
        Model
            The model.
        """
        return next(m for m in self.models if m.repo == repo)

    def controls(self, base: str) -> list[Model]:
        """The base's unrelated models.

        Parameters
        ----------
        base : str
            HuggingFace repo id.

        Returns
        -------
        list[Model]
            Base's unrelated models (controls).
        """
        return [self.model(m) for m in self.model(base).unrelated]


def load_dataset(path: Path = Path("data/models.yaml")) -> Dataset:
    """Loads the models dataset.

    Parameters
    ----------
    path : Path
        YAML file.

    Returns
    -------
    Dataset
        The dataset.
    """
    return yaml_decode(path.read_bytes(), Dataset)
