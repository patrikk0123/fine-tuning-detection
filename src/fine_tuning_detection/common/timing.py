from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from typing import Callable


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass(kw_only=True)
class TimedResult:
    """Run result started and finished timestamps.

    Attributes
    ----------
    started : str
        When the run started.
    finished : str
        When the run finished.
    """

    started: str = field(default="", compare=False)
    finished: str = field(default="", compare=False)


def timed[**P, R: TimedResult](run: Callable[P, R]) -> Callable[P, R]:
    """Stamps the returned result with started and finished timestamps."""

    @wraps(run)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = timestamp()
        result = run(*args, **kwargs)
        result.started, result.finished = started, timestamp()
        return result

    return wrapper
