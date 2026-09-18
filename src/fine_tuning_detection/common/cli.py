from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal

import torch

RESULTS_DIR = Path("results")

type Device = Literal["cpu", "cuda", "mps"]


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    float64 = torch.float64
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def run_name(method: str, candidate: str) -> str:
    """Unique run name.

    Parameters
    ----------
    method : str
        Method name, e.g. "origin_tracer_fast".
    candidate : str
        Candidate model name or path.

    Returns
    -------
    str
        "<method>_<candidate>_<timestamp>".
    """
    return f"{method}_{Path(candidate).name}_{datetime.now():%Y%m%d-%H%M%S}"
