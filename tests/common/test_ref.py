from fine_tuning_detection.common import (
    AdapterModel,
    ObfuscatedModel,
    TransformersModel,
)
from fine_tuning_detection.common.models.obfuscation import Transform


def test_key_without_revision_is_the_name() -> None:
    assert TransformersModel("org/model").key == "org/model"


def test_key_tracks_the_revision() -> None:
    first = TransformersModel("org/model", revision="aaa")
    second = TransformersModel("org/model", revision="bbb")

    assert first.key != second.key


def test_adapter_key_tracks_the_base_revision() -> None:
    first = AdapterModel("org/adapter", "org/base", base_revision="aaa")
    second = AdapterModel("org/adapter", "org/base", base_revision="bbb")

    assert first.key != second.key


def test_obfuscated_key_tracks_the_wrapped_revision() -> None:
    transforms = (Transform.permute_mlp,)
    first = ObfuscatedModel(TransformersModel("org/model", revision="aaa"), transforms)
    second = ObfuscatedModel(TransformersModel("org/model", revision="bbb"), transforms)

    assert first.key != second.key
