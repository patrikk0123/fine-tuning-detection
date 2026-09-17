import logging
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Optional

import torch
from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.cka_similarity import CkaConfig, CkaSimilarity
from fine_tuning_detection.common import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    check_model_compatibility,
    transformers_load_model_pair,
)
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.common.input_provider import TextInputProvider

app = App(name="cka_similarity", version=fine_tuning_detection.__version__)


class SupportedDtype(Enum):
    float16 = torch.float16
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int8 = torch.int8


def run_cka_similarity(
    base_model_name: str,
    candidate_model_name: str,
    device: str = "mps",
    config: CkaConfig = CkaConfig(),
    load_kwargs: Optional[dict] = None,
) -> dict:
    base_model, candidate_model, tokenizer = transformers_load_model_pair(
        base_model_name, candidate_model_name, device, load_kwargs
    )
    input_provider = TextInputProvider(tokenizer, n=config.num_sentences)

    if not check_model_compatibility(base_model, candidate_model):
        raise ValueError("Models are not compatible!")

    detector = CkaSimilarity(
        base_model, candidate_model, input_provider, device=device, config=config
    )

    return detector.run()


@app.default
def main(
    base: str,
    candidate: str,
    device: Literal["cpu", "cuda", "mps"] = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[CkaConfig, Parameter(name="")] = CkaConfig(),
    config_path: Optional[Path] = Path("cka_similarity.yaml"),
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
    config: Annotated[CkaConfig, Parameter(name="")]
        CKA similarity config.
    config_path: Optional[Path]
        Path to CKA similarity config file. If not provided, defaults to "cka_similarity.yaml".
    """
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )

    config = load_and_merge_config(config, config_path, CkaConfig)

    run_cka_similarity(
        base,
        candidate,
        device,
        config,
        load_kwargs={"dtype": dtype.value, "device_map": device},
    )


if __name__ == "__main__":
    app()
