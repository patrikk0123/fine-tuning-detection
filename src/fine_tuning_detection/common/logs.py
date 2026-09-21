import logging
from pathlib import Path
from typing import Mapping

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(levelname)-8s | %(message)s"

LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

BLOCK_WIDTH = 60

LOG_DIR = Path("logs")


def log_block(title: str, fields: Mapping[str, object]) -> None:
    """Log key-value pairs, with a title on top.

    Parameters
    ----------
    title : str
        First line of the block.
    fields : Mapping[str, object]
        Keys are left-aligned to the longest; values are logged with str(),
        except lists and tuples, which go one item per line under the key.
    """
    logger.info("=" * BLOCK_WIDTH)
    logger.info(title)
    if fields:
        width = max(len(key) for key in fields)
        for key, value in fields.items():
            if isinstance(value, (list, tuple)):
                logger.info(f"  {key:<{width}} =")
                for item in value:
                    logger.info(f"  {'':<{width}}   {item}")
            else:
                logger.info(f"  {key:<{width}} = {value}")
    logger.info("=" * BLOCK_WIDTH)


def configure_logging(name: str, level: int = logging.INFO) -> None:
    """Logs to stderr and to "logs/<name>.log".

    Parameters
    ----------
    name : str
        Log file (run name).
    level : int
        Logging level, by default INFO.
    """
    log_file = LOG_DIR / f"{name}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger.info(f"Logging to {log_file}")
