import json
import logging

from .cli import RESULTS_DIR
from .timing import timestamp

logger = logging.getLogger(__name__)


def write_result(name: str, save: bool, **payload: object) -> None:
    """Writes a run's result as JSON to "results/<name>.json", or to stdout.

    Parameters
    ----------
    name : str
        Result file (run name).
    save : bool
        Write to the file instead of stdout.
    **payload : object
        What to write.
    """
    payload["timestamp"] = timestamp()
    text = json.dumps(payload, indent=2, default=str)

    if not save:
        print(text)
        return

    output = RESULTS_DIR / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n")
    logger.info(f"Result written to {output}")
