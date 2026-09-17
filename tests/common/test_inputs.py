import torch

from fine_tuning_detection.common import (
    PADDING_SIDE,
    TextInputProvider,
    TokenInputProvider,
)
from tests.fixtures.tokenizer import FakeTokenizer


def test_token_inputs_yield_one_token_sequences() -> None:
    batches = list(TokenInputProvider([5, 6, 7, 8, 9], batch_size=2))

    assert [b.input_ids.shape for b in batches] == [(2, 1), (2, 1), (1, 1)]
    assert batches[0].input_ids.tolist() == [[5], [6]]
    assert batches[-1].input_ids.tolist() == [[9]]


def test_token_inputs_mask_is_all_ones() -> None:
    for batch in TokenInputProvider([1, 2, 3], batch_size=2):
        assert batch.attention_mask.tolist() == [[1]] * len(batch.input_ids)


def test_token_inputs_len_is_number_of_batches() -> None:
    assert len(TokenInputProvider(list(range(10)), batch_size=4)) == 3


def test_text_inputs_pad_to_the_longest_in_each_batch(tokenizer: FakeTokenizer) -> None:
    batches = list(
        TextInputProvider(["a b c", "a", "a b", "a b c d"], tokenizer, batch_size=2)
    )

    assert batches[0].input_ids.shape == (2, 3)
    assert batches[1].input_ids.shape == (2, 4)
    assert batches[0].attention_mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_text_inputs_pin_padding_side_and_pad_token(tokenizer: FakeTokenizer) -> None:
    tokenizer.padding_side = "left"
    tokenizer.pad_token = None

    TextInputProvider(["x"], tokenizer, batch_size=1)

    assert tokenizer.padding_side == PADDING_SIDE == "right"
    assert tokenizer.pad_token == tokenizer.eos_token


def test_batch_to_moves_both_tensors() -> None:
    batch = next(iter(TokenInputProvider([1], batch_size=1))).to("cpu")

    assert batch.input_ids.device == torch.device("cpu")
    assert batch.attention_mask.device == torch.device("cpu")
