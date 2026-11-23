import pytest
import torch

from fine_tuning_detection.origin_tracer import get_decoder_layer_parts, residual_mlp
from fine_tuning_detection.origin_tracer.reconstruction import (
    ResidualMLP,
    reconstruct_intermediate_states,
)
from tests.fixtures.models import HIDDEN_SIZE, build_base_model


@pytest.fixture
def forward() -> ResidualMLP:
    model = build_base_model()
    parts = get_decoder_layer_parts(model, model.model.layers[0])
    return residual_mlp(parts)


def test_recovers_a_known_state(forward: ResidualMLP) -> None:
    generator = torch.Generator().manual_seed(1)
    y = torch.randn(32, HIDDEN_SIZE, generator=generator)
    with torch.no_grad():
        z = forward(y)

    recovered, relative_residual = reconstruct_intermediate_states(
        forward, z, steps=600, lr=0.02, tolerance=1e-8
    )

    assert torch.allclose(recovered, y, atol=1e-3)
    assert float(relative_residual.max()) < 1e-5


def test_rows_are_inverted_independently(forward: ResidualMLP) -> None:
    """Batching is only an optimisation, row must not be influenced by its neighbours."""
    generator = torch.Generator().manual_seed(2)
    y = torch.randn(8, HIDDEN_SIZE, generator=generator)
    with torch.no_grad():
        z = forward(y)

    batched, _ = reconstruct_intermediate_states(
        forward, z, steps=400, lr=0.02, tolerance=0.0
    )
    alone, _ = reconstruct_intermediate_states(
        forward, z[3:4], steps=400, lr=0.02, tolerance=0.0
    )

    assert torch.allclose(batched[3:4], alone, atol=1e-6)


def test_residual_is_accurate(forward: ResidualMLP) -> None:
    generator = torch.Generator().manual_seed(3)
    z = torch.randn(16, HIDDEN_SIZE, generator=generator)

    recovered, relative_residual = reconstruct_intermediate_states(
        forward, z, steps=50, lr=0.02, tolerance=0.0
    )

    with torch.no_grad():
        expected = (forward(recovered) - z).norm(dim=-1) / z.norm(dim=-1)

    assert torch.allclose(relative_residual, expected, atol=1e-6)


def test_starts_from_the_initial_states(forward: ResidualMLP) -> None:
    generator = torch.Generator().manual_seed(4)
    y = torch.randn(8, HIDDEN_SIZE, generator=generator)
    with torch.no_grad():
        z = forward(y)

    recovered, relative_residual = reconstruct_intermediate_states(
        forward, z, steps=1, lr=0.02, tolerance=0.0, initial=y
    )

    assert torch.equal(recovered, y)
    assert float(relative_residual.max()) < 1e-6
