import logging
from pathlib import Path
from typing import Optional

from cyclopts import App

import fine_tuning_detection
from fine_tuning_detection.common import (
    SupportedDtype,
    configure_logging,
    transformers_load_merged_adapter,
)

logger = logging.getLogger(__name__)

app = App(name="merge_adapter", version=fine_tuning_detection.__version__)


@app.default
def main(
    base: str,
    adapter: str,
    output: Path,
    base_revision: Optional[str] = None,
    adapter_revision: Optional[str] = None,
    dtype: SupportedDtype = SupportedDtype.float32,
) -> None:
    """Merge a LoRA adapter into its base model and save the result.

    Parameters
    ----------
    base : str
        Base model name or path.
    adapter : str
        PEFT adapter name or path.
    output : Path
        Directory to save the merged model and tokenizer to.
    base_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the base. Defaults to latest.
    adapter_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the adapter. Defaults to latest.
    dtype : SupportedDtype
        Torch datatype to merge in.
    """
    configure_logging("merge_adapter")

    merged, tokenizer = transformers_load_merged_adapter(
        adapter, base, "cpu", dtype.value, adapter_revision, base_revision
    )
    merged.save_pretrained(output)
    tokenizer.save_pretrained(output)
    logger.info(f"Saved merged model to {output}")


if __name__ == "__main__":
    app()
