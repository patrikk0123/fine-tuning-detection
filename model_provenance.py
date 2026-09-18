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
    device: Device = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[
        ModelProvenanceConfig, Parameter(name="")
    ] = ModelProvenanceConfig(),
    config_path: Optional[Path] = Path("model_provenance.yaml"),
    save: bool = False,
) -> None:
    """Model provenance testing

    Parameters
    ----------
    base : str
        Suspected base model name or path.
    candidate : str
        Candidate model name or path.
    *controls : str
        One or more control model names or paths (unrelated models).
    device : Device
        Device to compute on.
    dtype : SupportedDtype
        Torch datatype.
    config: Annotated[ModelProvenanceConfig, Parameter(name="")]
        Model provenance testing config.
    config_path: Optional[Path]
        Path to Model provenance testing config file. If not provided, defaults to "model_provenance.yaml".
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

    config = load_and_merge_config(config, config_path, ModelProvenanceConfig)

    result = ModelProvenanceTester(
        TransformersModel(candidate, device, dtype.value),
        TransformersModel(base, device, dtype.value),
        [TransformersModel(name, device, dtype.value) for name in controls],
        config,
    ).run()

    write_result(
        name,
        save,
        method="model_provenance",
        candidate=candidate,
        base=base,
        controls=list(controls),
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        result=asdict(result),
    )


if __name__ == "__main__":
    app()
