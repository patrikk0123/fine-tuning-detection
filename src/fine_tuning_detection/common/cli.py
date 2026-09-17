import logging
from enum import Enum
from typing import Literal

import torch

from .log_constants import LOG_DATE_FORMAT, LOG_FORMAT

type Device = Literal["cpu", "cuda", "mps"]


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    float64 = torch.float64
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
