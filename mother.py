import logging
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

import torch
from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    transformers_load_model,
)
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.common.models import LoadKwargs
from fine_tuning_detection.mother import MotherConfig, MotherDetector, MotherResult

app = App(name="mother", version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def run_mother(
    model_names: list[str],
    device: str = "mps",
    config: MotherConfig = MotherConfig(),
    load_kwargs: Optional[LoadKwargs] = None,
) -> MotherResult:
    models = []
    for name in model_names:
        model, _ = transformers_load_model(name, device, load_kwargs)
        models.append(model)

    detector = MotherDetector(models, model_names, config=config)

    return detector.run()


@app.default
def main(
    *models: str,
    device: Literal["cpu", "cuda", "mps"] = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[MotherConfig, Parameter(name="")] = MotherConfig(),
    config_path: Optional[Path] = Path("mother.yaml"),
) -> None:
    """MoTHer (Model Tree Heritage Recovery)

    Parameters
    ----------
    *models: str
        Two or more model names or local paths.
    device: Literal["cpu", "cuda", "mps"]
        Device to load models on.
    dtype: SupportedDtype
        Torch datatype.
    config: Annotated[MotherConfig, Parameter(name="")]
        MoTHer config.
    config_path: Optional[Path]
        Path to MoTHer config file. Defaults to "mother.yaml".

    Raises
    ------
    ValueError
        Raised on validation error.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    if len(models) < 2:
        raise ValueError("At least 2 models required.")

    config = load_and_merge_config(config, config_path, MotherConfig)

    run_mother(
        list(models),
        device,
        config,
        load_kwargs={"dtype": dtype.value, "device_map": device},
    )


if __name__ == "__main__":
    app()
