import logging
from dataclasses import asdict
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Annotated, Callable, NamedTuple, Optional

import torch
from cyclopts import App, Parameter
from dataset import (
    Dataset,
    Expectation,
    ModelProvenanceEntry,
    OriginTracerEntry,
    SimilarityEntry,
    Tier,
    load_dataset,
)

import fine_tuning_detection
from fine_tuning_detection.common import (
    AdapterModel,
    Device,
    ModelRef,
    ObfuscatedModel,
    SupportedDtype,
    TransformersModel,
    configure_logging,
    free_model_memory,
    load_and_merge_config,
    run_name,
    write_result,
)
from fine_tuning_detection.common.cli import RESULTS_DIR
from fine_tuning_detection.common.models.obfuscation import Transform
from fine_tuning_detection.model_provenance import (
    ModelProvenanceConfig,
    ModelProvenanceTester,
)
from fine_tuning_detection.origin_tracer import (
    FastOriginTracer,
    FullOriginTracer,
    OriginTracerConfig,
)
from fine_tuning_detection.similarity import Similarity, SimilarityConfig

logger = logging.getLogger(__name__)

app = App(name="run_dataset", version=fine_tuning_detection.__version__)


class Method(str, Enum):
    """Detection method.

    ot-fast    : Origin Tracer, fast variant
    ot-full    : Origin Tracer, full variant
    mpt        : Model Provenance Testing
    similarity : Model similarity
    """

    ot_fast = "ot-fast"
    ot_full = "ot-full"
    mpt = "mpt"
    similarity = "similarity"


class Row(NamedTuple):
    child: str
    base: str
    expected: str
    got: str
    ok: Optional[bool]


class Run(NamedTuple):
    row: Row
    entry: dict[str, object]
    result: dict[str, object]


type Entry = OriginTracerEntry | ModelProvenanceEntry | SimilarityEntry

# change the child's value projection
FAST_BREAKING_TRANSFORMS = frozenset(
    {Transform.permute_attention, Transform.scale_attention}
)


class ModelRefs:
    """Transforms a dataset repo entry into a model reference.

    Parameters
    ----------
    dataset : Dataset
        The models dataset.
    device : Device
        Device to compute on.
    dtype : torch.dtype
        Torch datatype.
    obfuscation : tuple[Transform, ...]
        Transforms applied to every child. Empty is no transformation.
    obfuscation_seed : int
        RNG seed for the obfuscation.
    """

    def __init__(
        self,
        dataset: Dataset,
        device: Device,
        dtype: torch.dtype,
        obfuscation: tuple[Transform, ...] = (),
        obfuscation_seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.device = device
        self.dtype = dtype
        self.obfuscation = obfuscation
        self.obfuscation_seed = obfuscation_seed

    def ref(self, repo: str) -> ModelRef:
        """A model reference, adapters are merged onto their base.

        Parameters
        ----------
        repo : str
            HuggingFace repo id.

        Returns
        -------
        ModelRef
            The model reference.
        """
        model = self.dataset.model(repo)
        if model.base is None:
            return TransformersModel(repo, self.device, self.dtype, model.revision)

        base = self.dataset.model(model.base)
        return AdapterModel(
            repo, base.repo, self.device, self.dtype, model.revision, base.revision
        )

    def child(self, repo: str) -> ModelRef:
        """A child's model reference.

        Parameters
        ----------
        repo : str
            HuggingFace repo id.

        Returns
        -------
        ModelRef
            The model reference.
        """
        ref = self.ref(repo)
        if not self.obfuscation:
            return ref
        return ObfuscatedModel(ref, self.obfuscation, self.obfuscation_seed)


def _run_origin_tracer(
    entry: OriginTracerEntry,
    refs: ModelRefs,
    tracer: type[FastOriginTracer] | type[FullOriginTracer],
    config: OriginTracerConfig,
) -> Run:
    logger.info(f"Running {entry.child!r} vs {entry.base!r}")
    result = tracer(refs.child(entry.child), refs.ref(entry.base), config).run()

    if tracer is FullOriginTracer:
        expectation = entry.expect.full
    elif FAST_BREAKING_TRANSFORMS.intersection(refs.obfuscation):
        expectation = Expectation.undefined
    else:
        expectation = entry.expect.fast

    expected = entry.expected_rank(expectation)
    row = Row(
        entry.child,
        entry.base,
        "-" if expected is None else str(expected),
        f"{result.estimated_rank} ±{result.rank_variation}",
        None if expected is None else result.estimated_rank == expected,
    )

    free_model_memory()

    return Run(row, asdict(entry), asdict(result))


def _run_model_provenance(
    entry: ModelProvenanceEntry,
    refs: ModelRefs,
    config: ModelProvenanceConfig,
) -> Run:
    logger.info(f"Running {entry.child!r} vs {entry.base!r}")
    controls = [refs.ref(c.repo) for c in refs.dataset.controls(entry.base)]
    result = ModelProvenanceTester(
        refs.child(entry.child),
        refs.ref(entry.base),
        controls,
        config,
    ).run()

    row = Row(
        entry.child,
        entry.base,
        str(entry.derived),
        str(result.is_base),
        result.is_base == entry.derived,
    )

    free_model_memory()

    return Run(row, asdict(entry), asdict(result))


def _run_similarity(
    entry: SimilarityEntry, refs: ModelRefs, config: SimilarityConfig
) -> Run:
    logger.info(f"Running {entry.child!r} vs {entry.base!r}")
    result = Similarity(refs.child(entry.child), refs.ref(entry.base), config).run()
    row = Row(
        entry.child,
        entry.base,
        str(entry.derived),
        f"{result.mean_similarity:.3f}/{result.min_similarity:.3f}",
        None,
    )

    free_model_memory()

    return Run(row, asdict(entry), asdict(result))


def _guarded(entry: Entry, run: Callable[[], Run]) -> Run:
    """Runs one pair, catches and reports a failure."""
    try:
        return run()
    except Exception as error:
        logger.exception(f"Failed {entry.child!r} vs {entry.base!r}")
        free_model_memory()
        return Run(
            Row(entry.child, entry.base, "-", "error", False),
            asdict(entry),
            {"error": repr(error)},
        )


def _format_table(rows: list[Row]) -> list[str]:
    c_width = max((len(row.child) for row in rows), default=9)
    b_width = max((len(row.base) for row in rows), default=4)
    lines = [
        f"{'child':<{c_width}}  {'base':<{b_width}}  {'expected':<9}  {'got':<9}  ok"
    ]
    for row in rows:
        ok = "-" if row.ok is None else "yes" if row.ok else "NO"
        lines.append(
            f"{row.child:<{c_width}}  {row.base:<{b_width}}  "
            f"{row.expected:<9}  {row.got:<9}  {ok}"
        )

    scored = [row for row in rows if row.ok is not None]
    if scored:
        lines.append(f"{sum(row.ok for row in scored)}/{len(scored)} as expected")
    return lines


@app.default
def main(
    method: Method,
    tier: Optional[Tier] = None,
    child: Annotated[Optional[list[str]], Parameter(consume_multiple=True)] = None,
    base: Annotated[Optional[list[str]], Parameter(consume_multiple=True)] = None,
    arch: Annotated[Optional[list[str]], Parameter(consume_multiple=True)] = None,
    device: Device = "cpu",
    dtype: Optional[SupportedDtype] = None,
    dataset_path: Path = Path("data/models.yaml"),
    config_path: Optional[Path] = None,
    obfuscate: Annotated[
        Optional[list[Transform]], Parameter(consume_multiple=True)
    ] = None,
    obfuscation_seed: int = 0,
    origin_tracer: Annotated[
        OriginTracerConfig, Parameter(name="ot")
    ] = OriginTracerConfig(),
    model_provenance: Annotated[
        ModelProvenanceConfig, Parameter(name="mpt")
    ] = ModelProvenanceConfig(),
    similarity: Annotated[SimilarityConfig, Parameter(name="sim")] = SimilarityConfig(),
) -> None:
    """Runs one method over the dataset.

    Parameters
    ----------
    method : Method
        Which detection method to run.
    tier : Optional[Tier]
        Which tier to run. None runs all.
    child : Annotated[Optional[list[str]], Parameter(consume_multiple=True)]
        Only these children from dataset. None runs all.
    base : Annotated[Optional[list[str]], Parameter(consume_multiple=True)]
        Only pairs with these bases. None runs all.
    arch : Annotated[Optional[list[str]], Parameter(consume_multiple=True)]
        Only children of these architectures, e.g. gpt2. None runs all.
    device : Device
        Device to compute on.
    dtype : Optional[SupportedDtype]
        Torch datatype. None uses float32 for MPT, float64 otherwise.
    dataset_path : Path
        The models dataset YAML.
    config_path : Optional[Path]
        Config file for the chosen method.
    obfuscate : Annotated[Optional[list[Transform]], Parameter(consume_multiple=True)]
        Transforms to obfuscate every child with. None applies no transformation.
    obfuscation_seed : int
        RNG seed for the obfuscation.
    origin_tracer : Annotated[OriginTracerConfig, Parameter(name="ot")]
        Origin Tracer config.
    model_provenance : Annotated[ModelProvenanceConfig, Parameter(name="mpt")]
        Model Provenance config.
    similarity : Annotated[SimilarityConfig, Parameter(name="sim")]
        Similarity config.
    """
    if dtype is None:
        dtype = (
            SupportedDtype.float32 if method is Method.mpt else SupportedDtype.float64
        )
    obfuscation = tuple(t for t in Transform if t in (obfuscate or []))
    suffix = "_obfuscated" if obfuscation else ""
    name = run_name(
        f"run_dataset_{method.value}{suffix}", tier.value if tier else "all"
    )
    configure_logging(name)
    dataset = load_dataset(dataset_path)
    refs = ModelRefs(dataset, device, dtype.value, obfuscation, obfuscation_seed)

    def keep(entry: Entry) -> bool:
        return (
            (tier is None or entry.tier is tier)
            and (child is None or entry.child in child)
            and (base is None or entry.base in base)
            and (arch is None or dataset.model(entry.child).arch in arch)
        )

    if method is Method.similarity:
        config = load_and_merge_config(similarity, config_path, SimilarityConfig)
        runs = [
            _guarded(e, partial(_run_similarity, e, refs, config))
            for e in dataset.model_similarity
            if keep(e)
        ]
    elif method is Method.mpt:
        config = load_and_merge_config(
            model_provenance, config_path, ModelProvenanceConfig
        )
        runs = [
            _guarded(e, partial(_run_model_provenance, e, refs, config))
            for e in dataset.model_provenance
            if keep(e)
        ]
    else:
        config = load_and_merge_config(origin_tracer, config_path, OriginTracerConfig)
        tracer = FullOriginTracer if method is Method.ot_full else FastOriginTracer
        runs = [
            _guarded(e, partial(_run_origin_tracer, e, refs, tracer, config))
            for e in dataset.origin_tracer
            if keep(e)
        ]

    table = _format_table([run.row for run in runs])
    for line in table:
        logger.info(line)
    write_result(
        name,
        True,
        method=method.value,
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        obfuscation=(
            {"transforms": [t.value for t in obfuscation], "seed": obfuscation_seed}
            if obfuscation
            else None
        ),
        runs=[
            {"entry": run.entry, "result": run.result, "ok": run.row.ok} for run in runs
        ],
    )
    (RESULTS_DIR / f"{name}.txt").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    app()
