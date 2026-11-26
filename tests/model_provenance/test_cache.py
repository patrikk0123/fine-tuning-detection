from pathlib import Path

import torch

from fine_tuning_detection.model_provenance import ProvenanceCache, cache_fingerprint


def test_load_returns_what_was_saved(tmp_path: Path) -> None:
    cache = ProvenanceCache(str(tmp_path))
    prompts, tokens = ["a", "b"], ["x", "y"]

    cache.save("model", prompts, tokens)

    assert cache.load("model", prompts) == tokens


def test_miss_returns_none(tmp_path: Path) -> None:
    assert ProvenanceCache(str(tmp_path)).load("model", ["a"]) is None


def test_different_model_misses(tmp_path: Path) -> None:
    cache = ProvenanceCache(str(tmp_path))
    cache.save("model_a", ["a"], ["x"])

    assert cache.load("model_b", ["a"]) is None


def test_different_prompts_miss(tmp_path: Path) -> None:
    cache = ProvenanceCache(str(tmp_path))
    cache.save("model", ["a", "b"], ["x", "y"])

    assert cache.load("model", ["a", "c"]) is None


def test_different_fingerprint_misses(tmp_path: Path) -> None:
    prompts, tokens = ["a", "b"], ["x", "y"]
    ProvenanceCache(str(tmp_path), "pad=right|dtype=float32").save(
        "model", prompts, tokens
    )

    other = ProvenanceCache(str(tmp_path), "pad=left|dtype=float32")

    assert other.load("model", prompts) is None


def test_fingerprint_tracks_dtype() -> None:
    float32 = cache_fingerprint(torch.float32, "cpu")
    bfloat16 = cache_fingerprint(torch.bfloat16, "cpu")

    assert float32 != bfloat16


def test_fingerprint_tracks_device() -> None:
    cpu = cache_fingerprint(torch.float32, "cpu")
    mps = cache_fingerprint(torch.float32, "mps")

    assert cpu != mps


def test_fingerprint_is_stable_across_calls() -> None:
    assert cache_fingerprint(torch.float32, "cpu") == cache_fingerprint(
        torch.float32, "cpu"
    )
