from pathlib import Path

import pytest

from fine_tuning_detection.common import (
    get_sentences,
    load_sentences,
    sample_nltk_sentences,
)


@pytest.fixture
def sentences_file(tmp_path: Path) -> Path:
    path = tmp_path / "sentences.txt"
    path.write_text("first line\n\nsecond line\n   \nthird line \n")
    return path


def test_load_sentences_skips_blank_lines_but_keeps_trailing_spaces(
    sentences_file: Path,
) -> None:
    assert sorted(load_sentences(sentences_file, 10, seed=0)) == [
        "first line",
        "second line",
        "third line ",
    ]


def test_load_sentences_returns_at_most_n(sentences_file: Path) -> None:
    assert len(load_sentences(sentences_file, 2, seed=1)) == 2


def test_load_sentences_is_deterministic_per_seed(sentences_file: Path) -> None:
    assert load_sentences(sentences_file, 3, seed=2) == load_sentences(
        sentences_file, 3, seed=2
    )


def test_get_sentences_reads_the_file_when_given_a_path(sentences_file: Path) -> None:
    assert get_sentences(sentences_file, 3, seed=3) == load_sentences(
        sentences_file, 3, seed=3
    )


@pytest.mark.slow
def test_brown_sentences_respect_length_bounds() -> None:
    """Needs the NLTK Brown corpus, downloaded on first use."""
    sentences = sample_nltk_sentences(50, seed=4, min_words=5, max_words=20)

    assert len(sentences) == 50
    assert all(5 <= len(s.split()) <= 20 for s in sentences)


@pytest.mark.slow
def test_get_sentences_falls_back_to_brown_without_a_path() -> None:
    assert get_sentences(None, 5, seed=5) == sample_nltk_sentences(5, seed=5)
