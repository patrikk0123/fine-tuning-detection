import logging
from pathlib import Path
from typing import Optional

from cyclopts import App
from dataset import Dataset, Tier, load_dataset
from huggingface_hub import list_repo_files, snapshot_download

import fine_tuning_detection
from fine_tuning_detection.common import configure_logging

logger = logging.getLogger(__name__)

# data that from_pretrained never reads
IGNORE_PATTERNS = [
    "onnx/*",
    "*.onnx",
    "*.tflite",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.gguf",
    "checkpoint-*/*",
    "last-checkpoint/*",
    "runs/*",
    "*.pt",
    "*.pth",
]

app = App(name="precache_models", version=fine_tuning_detection.__version__)


def _repos(dataset: Dataset, tier: Optional[Tier]) -> list[str]:
    if tier is None:
        return [m.repo for m in dataset.models]

    repos: list[str] = []

    for entry in dataset.origin_tracer + dataset.model_provenance:
        if entry.tier is not tier:
            continue

        candidate = dataset.model(entry.candidate)
        base = dataset.model(entry.base)

        repos.append(candidate.repo)
        if candidate.base:
            repos.append(candidate.base)

        repos.append(base.repo)
        repos.extend(base.unrelated)

    return list(dict.fromkeys(repos))


@app.default
def main(
    tier: Optional[Tier] = None,
    dataset_path: Path = Path("data/models.yaml"),
) -> None:
    """Downloads the dataset's models into the HuggingFace cache.

    What is already cached at the revision is skipped.

    Parameters
    ----------
    tier : Optional[Tier]
        Only this tier. None downloads all.
    dataset_path : Path
        The models dataset YAML.
    """
    configure_logging("precache_models")
    dataset = load_dataset(dataset_path)
    repos = _repos(dataset, tier)

    logger.info(f"{len(repos)} repos")
    for i, repo in enumerate(repos, 1):
        model = dataset.model(repo)
        logger.info(f"[{i}/{len(repos)}] {model.repo} @ {model.revision}")

        ignore = list(IGNORE_PATTERNS)
        if any(
            f.endswith(".safetensors")
            for f in list_repo_files(model.repo, revision=model.revision)
        ):
            ignore.append("*.bin")

        snapshot_download(model.repo, revision=model.revision, ignore_patterns=ignore)
    logger.info("done")


if __name__ == "__main__":
    app()
