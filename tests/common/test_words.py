from pathlib import Path

import pytest

from fine_tuning_detection.common import get_words, load_words, sample_nltk_words


@pytest.fixture
def words_file(tmp_path: Path) -> Path:
    path = tmp_path / "words.txt"
    path.write_text("apple\n\nbanana\n   \ncherry \n")
    return path


def test_load_words_skips_blank_lines_and_strips(words_file: Path) -> None:
    assert sorted(load_words(words_file, seed=0)) == ["apple", "banana", "cherry"]


def test_load_words_is_deterministic_per_seed(words_file: Path) -> None:
    assert load_words(words_file, seed=1) == load_words(words_file, seed=1)


def test_get_words_reads_the_file_when_given_a_path(words_file: Path) -> None:
    assert get_words(words_file, seed=2) == load_words(words_file, seed=2)


@pytest.mark.slow
def test_get_words_falls_back_to_nltk_without_a_path() -> None:
    assert get_words(None, seed=3) == sample_nltk_words(seed=3)
