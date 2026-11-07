from dataclasses import asdict
from enum import Enum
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
    run_name,
    write_result,
)
from fine_tuning_detection.common.configs import load_and_merge_config
from fine_tuning_detection.origin_tracer import (
    FastOriginTracer,
    FullOriginTracer,
    OriginTracerConfig,
)

app = App(name="origin_tracer", version=fine_tuning_detection.__version__)


class Variant(str, Enum):
    """Origin Tracer variant.

    fast : compares the value projections directly
    full : fully reconstructs the child's intermediate states
    """

    fast = "fast"
    full = "full"


@app.default
def main(
    base: str,
    child: str,
    base_revision: Optional[str] = None,
    child_revision: Optional[str] = None,
    adapter: bool = False,
    variant: Variant = Variant.full,
    device: Device = "mps",
    dtype: SupportedDtype = SupportedDtype.float32,
    config: Annotated[OriginTracerConfig, Parameter(name="")] = OriginTracerConfig(),
    config_path: Optional[Path] = Path("configs/origin_tracer.yaml"),
    save: bool = False,
) -> None:
    """Origin Tracer

    Detects whether a child model is a LoRA fine-tune from a base model and
    estimates the LoRA rank.

    Parameters
    ----------
    base: str
        Base model name or path.
    child: str
        Child model name or path.
    base_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the base. Defaults to latest.
    child_revision : Optional[str]
        HuggingFace commit hash, tag or branch of the child. Defaults to latest.
    adapter : bool
        The child is a LoRA adapter, merge it onto the base. Assumes child is trained on a base.
    variant: Variant
        "full" runs the paper's algorithm, "fast" runs without reconstruction.
    device: Device
        Device to compute on.
    dtype: SupportedDtype
        Torch datatype.
    config: Annotated[OriginTracerConfig, Parameter(name="")]
        Origin Tracer config.
    config_path: Optional[Path]
        Path to Origin Tracer config file. Defaults to "configs/origin_tracer.yaml".
    save : bool
        Write the result JSON to "results/<run>.json" instead of stdout.
    """
    name = run_name(f"origin_tracer_{variant.value}", child)
    configure_logging(name)

    config = load_and_merge_config(config, config_path, OriginTracerConfig)

    tracer = FullOriginTracer if variant is Variant.full else FastOriginTracer
    result = tracer(
        AdapterModel(child, base, device, dtype.value, child_revision, base_revision)
        if adapter
        else TransformersModel(child, device, dtype.value, child_revision),
        TransformersModel(base, device, dtype.value, base_revision),
        config,
    ).run()

    write_result(
        name,
        save,
        method="origin_tracer",
        variant=variant.value,
        child=child,
        child_revision=child_revision,
        base=base,
        base_revision=base_revision,
        device=device,
        dtype=dtype.name,
        config=asdict(config),
        result=asdict(result),
    )


if __name__ == "__main__":
    app()
