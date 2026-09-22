import logging
from pathlib import Path
from typing import Annotated, Optional

import torch
from cyclopts import App, Parameter
from transformers import PreTrainedModel

import fine_tuning_detection
from fine_tuning_detection.common import (
    SupportedDtype,
    configure_logging,
    transformers_load_merged_adapter,
    transformers_load_model,
)
from fine_tuning_detection.common.models.obfuscation import (
    permute_attention,
    permute_mlp,
    scale_attention,
    scale_mlp,
)

logger = logging.getLogger(__name__)

app = App(name="obfuscate_model", version=fine_tuning_detection.__version__)

TRANSFORMS = {
    "permute_attention": permute_attention,
    "permute_mlp": permute_mlp,
    "scale_attention": scale_attention,
    "scale_mlp": scale_mlp,
}


def _sample_logits(model: PreTrainedModel, seed: int) -> torch.Tensor:
    """Logits [4, 16, vocab]."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (4, 16), generator=generator)
    with torch.no_grad():
        return model(ids).logits


@app.default
def main(
    model_name: str,
    output: Path,
    *,
    adapter: Optional[str] = None,
    revision: Optional[str] = None,
    adapter_revision: Optional[str] = None,
    permute_attention: bool = False,
    permute_mlp: bool = False,
    scale_attention: bool = False,
    scale_mlp: bool = False,
    everything: Annotated[bool, Parameter(name="--all")] = False,
    dtype: SupportedDtype = SupportedDtype.float32,
    seed: int = 0,
) -> None:
    """Obfuscates model's weights without changing its result.

    Parameters
    ----------
    model_name : str
        Model name or path, taken as base when --adapter is given.
    output : Path
        Directory to save the obfuscated model and tokenizer to.
    adapter : Optional[str]
        LoRA adapter to merge onto the model.
    revision : Optional[str]
        HuggingFace commit hash, tag or branch of the model. Defaults to latest.
    adapter_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the adapter. Defaults to latest.
    permute_attention : bool
        Shuffle the value projection's rows and the query heads, undone in the output projection.
    permute_mlp : bool
        Shuffle the MLP's hidden dimension, undone in the down projection.
    scale_attention : bool
        Rescale the value projection's rows, undone in the output projection.
    scale_mlp : bool
        Rescale the up projection's rows, undone in the down projection.
    everything : Annotated[bool, Parameter(name="--all")]
        Apply every transform.
    dtype : SupportedDtype
        Torch datatype.
    seed : int
        RNG seed for the permutations and scale transformations.

    Raises
    ------
    ValueError
        Raised when no transform is selected, or the check fails.
    """
    configure_logging(f"obfuscate_model_{Path(model_name).name}")

    selected = [
        name
        for name, on in (
            ("permute_attention", permute_attention),
            ("permute_mlp", permute_mlp),
            ("scale_attention", scale_attention),
            ("scale_mlp", scale_mlp),
        )
        if on or everything
    ]

    if not selected:
        raise ValueError("No transformation selected.")

    if adapter:
        model, tokenizer = transformers_load_merged_adapter(
            adapter, model_name, "cpu", dtype.value, adapter_revision, revision
        )
    else:
        model, tokenizer = transformers_load_model(
            model_name, "cpu", {"dtype": dtype.value}, revision
        )
    model.eval()

    before = _sample_logits(model, seed)

    for i, name in enumerate(selected):
        logger.info(f"Applying {name}")
        TRANSFORMS[name](model, seed=seed + i)

    after = _sample_logits(model, seed)

    difference = float((after - before).abs().max() / before.abs().max())
    logger.info(f"Relative logit change: {difference:.1e}")
    if difference > 1e-4:
        raise ValueError(f"Obfuscation changed the model's output: {difference:.1e}")

    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    logger.info(f"Saved obfuscated model to {output}")


if __name__ == "__main__":
    app()
