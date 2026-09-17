from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    Device,
    SupportedDtype,
    TransformersModel,
    configure_logging,
)
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.origin_tracer import (
    FastOriginTracer,
    FullOriginTracer,
    OriginTracerConfig,
)

app = App(name="origin_tracer", version=fine_tuning_detection.__version__)


class Variant(str, Enum):
    """Origin Tracer variant.

    fast : compares the value projections directly
    full : fully reconstructs the candidate's intermediate states
    """

    fast = "fast"
    full = "full"


@app.default
def main(
    base: str,
    candidate: str,
    variant: Variant = Variant.full,
    device: Device = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[OriginTracerConfig, Parameter(name="")] = OriginTracerConfig(),
    config_path: Optional[Path] = Path("origin_tracer.yaml"),
) -> None:
    """Origin Tracer

    Detects whether a candidate model is a LoRA fine-tune from a base model and
    estimates the LoRA rank.

    Parameters
    ----------
    base: str
        Base model name or path.
    candidate: str
        Candidate model name or path.
    variant: Variant
        "full" runs the paper's algorithm, "fast" runs without reconstruction.
    device: Device
        Device to compute on.
    dtype: SupportedDtype
        Torch datatype.
    config: Annotated[OriginTracerConfig, Parameter(name="")]
        Origin Tracer config.
    config_path: Optional[Path]
        Path to Origin Tracer config file. Defaults to "origin_tracer.yaml".
    """
    configure_logging()

    config = load_and_merge_config(config, config_path, OriginTracerConfig)

    tracer = FullOriginTracer if variant is Variant.full else FastOriginTracer
    tracer(
        TransformersModel(candidate, device, dtype.value),
        TransformersModel(base, device, dtype.value),
        config,
    ).run()


if __name__ == "__main__":
    app()
