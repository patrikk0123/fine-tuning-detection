import random

import pytest

pytest_plugins = [
    "tests.fixtures.models",
    "tests.fixtures.tokenizer",
    "tests.fixtures.obfuscation",
    "tests.fixtures.prompts",
    "tests.fixtures.real_models",
]


@pytest.fixture
def rng() -> random.Random:
    return random.Random(2026123)
