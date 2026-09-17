from typing import Callable

import torch.nn as nn

type ParameterFilter = Callable[[str, nn.Parameter], bool]
