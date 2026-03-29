from dataclasses import fields
from pathlib import Path
from typing import Type, TypeVar

from mashumaro.codecs.yaml import yaml_decode

T = TypeVar("T")


def load_and_merge_config(
    cli_config: T, config_path: Path | None, config_class: Type[T]
) -> T:
    if config_path and config_path.exists():
        file_config = yaml_decode(config_path.read_bytes(), config_class)

        for f in fields(config_class):
            if getattr(cli_config, f.name) == f.default:
                setattr(cli_config, f.name, getattr(file_config, f.name))

    return cli_config
