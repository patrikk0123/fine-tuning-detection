from typing import Protocol


class DetectorResult(Protocol):
    """A method's result."""

    def summary(self) -> dict[str, object]:
        """Detection method result summary.

        Returns
        -------
        dict[str, object]
            Key to value.
        """
        ...


class Detector(Protocol):
    """Detection method."""

    def run(self) -> DetectorResult: ...
