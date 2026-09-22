import logging
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

import torch
from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    check_model_compatibility,
    transformers_load_model_pair,
)
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.common.input_provider import TextInputProvider
from fine_tuning_detection.similarity import Similarity, SimilarityConfig

app = App(name="similarity", version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def run_similarity(
    base_model_name: str,
    candidate_model_name: str,
    device: str = "mps",
    config: SimilarityConfig = SimilarityConfig(),
    load_kwargs: Optional[dict] = None,
) -> dict:
    base_model, candidate_model, tokenizer = transformers_load_model_pair(
        base_model_name, candidate_model_name, device, load_kwargs
    )
    input_provider = TextInputProvider(tokenizer, n=config.num_sentences)

    if not check_model_compatibility(base_model, candidate_model):
        raise ValueError("Models are not compatible!")

    detector = Similarity(
        base_model, candidate_model, input_provider, device=device, config=config
    )

    return detector.run()


@app.default
def main(
    base: str,
    candidate: str,
    device: Literal["cpu", "cuda", "mps"] = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[SimilarityConfig, Parameter(name="")] = SimilarityConfig(),
    config_path: Optional[Path] = Path("similarity.yaml"),
) -> None:
    """CKA similarity

    Parameters
    ----------
    base: str
        Base model name or path.
    candidate: str
        Candidate model name or path.
    device: Literal["cpu", "cuda", "mps"]
        Device to compute on.
    dtype: SupportedDtype
        Torch datatype.
    config: Annotated[SimilarityConfig, Parameter(name="")]
        CKA similarity config.
    config_path: Optional[Path]
        Path to CKA similarity config file. If not provided, defaults to "similarity.yaml".
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    config = load_and_merge_config(config, config_path, SimilarityConfig)

    run_similarity(
        base,
        candidate,
        device,
        config,
        load_kwargs={"dtype": dtype.value, "device_map": device},
    )


if __name__ == "__main__":
    app()
