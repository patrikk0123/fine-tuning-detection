import logging
from typing import Mapping

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(levelname)-8s | %(message)s"

LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

BLOCK_WIDTH = 60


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
