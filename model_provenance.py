import logging
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

import torch
from cyclopts import App, Parameter, ValidationError

import fine_tuning_detection
from fine_tuning_detection.common import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    LoadKwargs,
    load_and_merge_config,
    transformers_load_model,
)
from fine_tuning_detection.model_provenance import (
    ModelProvenanceConfig,
    ModelProvenanceResult,
    ModelProvenanceTester,
)

app = App(name="model_provenance", version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def run_model_provenance_test(
    base_model_name: str,
    candidate_model_name: str,
    control_model_names: list[str],
    device: str = "mps",
    config: ModelProvenanceConfig = ModelProvenanceConfig(),
    load_kwargs: Optional[LoadKwargs] = None,
) -> ModelProvenanceResult:

    candidate_model, candidate_tokenizer = transformers_load_model(
        candidate_model_name, device, load_kwargs
    )

    tester = ModelProvenanceTester(
        candidate_model,
        candidate_tokenizer,
        base_model_name,
        control_model_names,
        device,
        load_kwargs,
        config,
    )

    return tester.run()


@app.default
def main(
    base: str,
    candidate: str,
    *controls: str,
    device: Literal["cpu", "cuda", "mps"] = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[
        ModelProvenanceConfig, Parameter(name="")
    ] = ModelProvenanceConfig(),
    config_path: Optional[Path] = Path("model_provenance.yaml"),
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
    device : Literal["cpu", "cuda", "mps"]
        Device to compute on.
    dtype : SupportedDtype
        Torch datatype.
    config: Annotated[ModelProvenanceConfig, Parameter(name="")]
        Model provenance testing config.
    config_path: Optional[Path]
        Path to Model provenance testing config file. If not provided, defaults to "model_provenance.yaml".

    Raises
    ------
    ValidationError
        Raised on validation error.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    if not controls:
        raise ValidationError("At least one control model is required.")

    config = load_and_merge_config(config, config_path, ModelProvenanceConfig)

    run_model_provenance_test(
        base,
        candidate,
        list(controls),
        device,
        config,
        load_kwargs={"dtype": dtype.value, "device_map": device},
    )


if __name__ == "__main__":
    app()
