import logging
from enum import Enum
from typing import Literal

import torch
from cyclopts import App

import fine_tuning_detection
from fine_tuning_detection.common import LOG_DATE_FORMAT, LOG_FORMAT
from fine_tuning_detection.origin_tracer import run_fast_origin_tracer

app = App(version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int8 = torch.int8


@app.default
def main(
    base: str,
    candidate: str,
    device: Literal["cpu", "cuda", "mps"] = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
) -> None:
    """Origin Tracer [Fast]

    Fast Origin Tracer variant, without intermediate states reconstruction.

    Parameters
    ----------
    base: str
        Base model name or path.
    candidate: str
        Candidate model name or path.
    device: Literal["cpu", "cuda", "mps"]
        Device to compute on.
    dtype: SupportedDtype
        Torch datatype.
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    print(dtype.value)

    run_fast_origin_tracer(
        base,
        candidate,
        device,
        load_kwargs={"dtype": dtype.value, "device_map": device},
    )


if __name__ == "__main__":
    app()
