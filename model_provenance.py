from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Optional

from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    AdapterModel,
    Device,
    ModelRef,
    QueryModel,
    SupportedDtype,
    TransformersModel,
    configure_logging,
    load_and_merge_config,
    parse_api_model,
    run_name,
    write_result,
)
from fine_tuning_detection.model_provenance import (
    ModelProvenanceConfig,
    ModelProvenanceTester,
)

app = App(name="model_provenance", version=fine_tuning_detection.__version__)


@app.default
def main(
    base: str,
    candidate: str,
    *controls: str,
    base_revision: Optional[str] = None,
    candidate_revision: Optional[str] = None,
    control_revisions: Optional[list[str]] = None,
    adapter: bool = False,
    device: Device = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[
        ModelProvenanceConfig, Parameter(name="")
    ] = ModelProvenanceConfig(),
    config_path: Optional[Path] = Path("configs/model_provenance.yaml"),
    save: bool = False,
) -> None:
    """Model provenance testing

    Parameters
    ----------
    base : str
        Suspected base model name, path, or API model.
    candidate : str
        Candidate model name, path, or API model.
    *controls : str
        One or more control model names, paths, or API models (unrelated models).
    base_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the base. Defaults to latest.
    candidate_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the candidate. Defaults to latest.
    control_revisions : Optional[list[str]]
        One revision per control, in the same order. Defaults to latest for all.
    adapter : bool
        The candidate is a LoRA adapter, merge it onto the base in memory. Assumes candidate is trained on a base
    device : Device
        Device to compute on.
    dtype : SupportedDtype
        Torch datatype.
    config: Annotated[ModelProvenanceConfig, Parameter(name="")]
        Model provenance testing config.
    config_path: Optional[Path]
        Path to Model provenance testing config file. If not provided, defaults to "configs/model_provenance.yaml".
    save : bool
        Write the result JSON to "results/<run>.json" instead of stdout.

    Raises
    ------
    ValueError
        Raised on validation error.
    """
    name = run_name("model_provenance", candidate)
    configure_logging(name)

    if not controls:
        raise ValueError("At least one control model is required.")
    revisions: list[Optional[str]] = list(control_revisions or [None] * len(controls))
    if len(revisions) != len(controls):
        raise ValueError("One --control-revisions entry per control.")

    config = load_and_merge_config(config, config_path, ModelProvenanceConfig)

    def model(name: str, revision: Optional[str]) -> ModelRef | QueryModel:
        return parse_api_model(name) or TransformersModel(
            name, device, dtype.value, revision
        )

    result = ModelProvenanceTester(
        AdapterModel(
            candidate, base, device, dtype.value, candidate_revision, base_revision
        )
        if adapter
        else model(candidate, candidate_revision),
        model(base, base_revision),
        [model(name, revision) for name, revision in zip(controls, revisions)],
        config,
    ).run()

    write_result(
        name,
        save,
        method="model_provenance",
        candidate=candidate,
        candidate_revision=candidate_revision,
        base=base,
        base_revision=base_revision,
        controls=list(controls),
        control_revisions=control_revisions,
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        result=asdict(result),
    )


if __name__ == "__main__":
    app()
