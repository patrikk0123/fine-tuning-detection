from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Optional

from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    Device,
    SupportedDtype,
    TransformersModel,
    configure_logging,
    load_and_merge_config,
    run_name,
    write_result,
)
from fine_tuning_detection.mother import MotherConfig, MotherDetector

app = App(name="mother", version=fine_tuning_detection.__version__)


@app.default
def main(
    *models: str,
    revisions: Optional[list[str]] = None,
    device: Device = "cpu",
    dtype: SupportedDtype = SupportedDtype.float64,
    config: Annotated[MotherConfig, Parameter(name="")] = MotherConfig(),
    config_path: Optional[Path] = Path("configs/mother.yaml"),
    save: bool = False,
) -> None:
    """MoTHer (Model Tree Heritage Recovery)

    Parameters
    ----------
    *models : str
        Two or more model names or paths.
    revisions : Optional[list[str]]
        One HuggingFace commit hash, tag or branch per model, in the same order.
        Defaults to latest for all.
    device : Device
        Device to compute on.
    dtype : SupportedDtype
        Torch datatype.
    config : Annotated[MotherConfig, Parameter(name="")]
        MoTHer config.
    config_path : Optional[Path]
        Path to MoTHer config file. Defaults to "configs/mother.yaml".
    save : bool
        Write the result JSON to "results/<run>.json" instead of stdout.

    Raises
    ------
    ValueError
        Raised on validation error.
    """
    if len(models) < 2:
        raise ValueError("At least 2 models required.")
    name = run_name("mother", models[0])
    configure_logging(name)

    model_revisions: list[Optional[str]] = list(revisions or [None] * len(models))
    if len(model_revisions) != len(models):
        raise ValueError("One --revisions entry per model.")

    config = load_and_merge_config(config, config_path, MotherConfig)

    result = MotherDetector(
        [
            TransformersModel(model, device, dtype.value, revision)
            for model, revision in zip(models, model_revisions)
        ],
        config=config,
    ).run()

    write_result(
        name,
        save,
        method="mother",
        models=list(models),
        revisions=revisions,
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        result=asdict(result),
    )


if __name__ == "__main__":
    app()
