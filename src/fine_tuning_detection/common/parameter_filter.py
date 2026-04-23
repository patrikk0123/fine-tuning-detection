from typing import Callable

import torch.nn as nn

ParameterFilter = Callable[[str, nn.Parameter], bool]
