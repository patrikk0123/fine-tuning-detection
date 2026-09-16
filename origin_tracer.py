import logging
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

import torch
from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import LOG_DATE_FORMAT, LOG_FORMAT, TransformersModel
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.origin_tracer import (
    OriginTracerConfig,
    run_fast_origin_tracer,
    run_full_origin_tracer,
)

app = App(name="origin_tracer", version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    float64 = torch.float64
    bfloat16 = torch.bfloat16
    int8 = torch.int8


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
    device: Literal["cpu", "cuda", "mps"] = "mps",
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
    device: Literal["cpu", "cuda", "mps"]
        Device to compute on.
    dtype: SupportedDtype
        Torch datatype.
    config: Annotated[OriginTracerConfig, Parameter(name="")]
        Origin Tracer config.
    config_path: Optional[Path]
        Path to Origin Tracer config file. Defaults to "origin_tracer.yaml".
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    config = load_and_merge_config(config, config_path, OriginTracerConfig)

    run = run_full_origin_tracer if variant is Variant.full else run_fast_origin_tracer
    run(
        TransformersModel(base, device, dtype.value),
        TransformersModel(candidate, device, dtype.value),
        config=config,
    )


if __name__ == "__main__":
    app()
