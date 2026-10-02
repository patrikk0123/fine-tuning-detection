from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Optional

from cyclopts import App, Parameter

import fine_tuning_detection
from fine_tuning_detection.common import (
    AdapterModel,
    Device,
    SupportedDtype,
    TransformersModel,
    configure_logging,
    load_and_merge_config,
    run_name,
    write_result,
)
from fine_tuning_detection.similarity import Similarity, SimilarityConfig

app = App(name="similarity", version=fine_tuning_detection.__version__)


@app.default
def main(
    base: str,
    candidate: str,
    base_revision: Optional[str] = None,
    candidate_revision: Optional[str] = None,
    adapter: bool = False,
    device: Device = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[SimilarityConfig, Parameter(name="")] = SimilarityConfig(),
    config_path: Optional[Path] = Path("configs/similarity.yaml"),
    save: bool = False,
) -> None:
    """CKA similarity

    Compares a candidate model's activations to a base model's, layer by layer.

    Parameters
    ----------
    base : str
        Base model name or path.
    candidate : str
        Candidate model name or path.
    base_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the base. Defaults to latest.
    candidate_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the candidate. Defaults to latest.
    adapter : bool
        The candidate is a LoRA adapter trained on the base, merge it onto the base.
    device : Device
        Device to compute on.
    dtype : SupportedDtype
        Torch datatype.
    config : Annotated[SimilarityConfig, Parameter(name="")]
        Similarity config.
    config_path : Optional[Path]
        Path to Similarity config file. Defaults to "configs/similarity.yaml".
    save : bool
        Write the result JSON to "results/<run>.json" instead of stdout.
    """
    name = run_name("similarity", candidate)
    configure_logging(name)

    config = load_and_merge_config(config, config_path, SimilarityConfig)

    result = Similarity(
        AdapterModel(
            candidate, base, device, dtype.value, candidate_revision, base_revision
        )
        if adapter
        else TransformersModel(candidate, device, dtype.value, candidate_revision),
        TransformersModel(base, device, dtype.value, base_revision),
        config,
    ).run()

    write_result(
        name,
        save,
        method="similarity",
        candidate=candidate,
        candidate_revision=candidate_revision,
        base=base,
        base_revision=base_revision,
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        result=asdict(result),
    )


if __name__ == "__main__":
    app()
