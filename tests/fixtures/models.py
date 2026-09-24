"""Synthetic Llama models with a fine-tuning relationship fixed by construction.

Real checkpoints make poor tests: the true rank or lineage is a claim in a
model card, not a fact the test can rely on. Building the relationship here
means any deviation from the expected answer is an implementation defect.
"""

import copy
from dataclasses import dataclass

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

VOCAB_SIZE = 256
HIDDEN_SIZE = 64
NUM_LAYERS = 4
NUM_HEADS = 4
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS


@dataclass
class ModelPair:
    base: LlamaForCausalLM
    candidate: LlamaForCausalLM
    rank: int


def llama_layers(model: LlamaForCausalLM) -> list[LlamaDecoderLayer]:
    return [
        layer for layer in model.model.layers if isinstance(layer, LlamaDecoderLayer)
    ]


def build_base_model(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=2 * HIDDEN_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_HEADS,
        vocab_size=VOCAB_SIZE,
    )
    return LlamaForCausalLM(config).eval().float()


def apply_lora(
    model: LlamaForCausalLM,
    rank: int,
    scale: float = 0.05,
    target: str = "self_attn.v_proj",
) -> None:
    """Add a rank `rank` update to every layer's `target` projection."""
    generator = torch.Generator().manual_seed(rank)
    with torch.no_grad():
        for layer in llama_layers(model):
            projection = layer.get_submodule(target)
            assert isinstance(projection, torch.nn.Linear), target
            weight = projection.weight
            down = torch.randn(weight.shape[0], rank, generator=generator) * scale
            up = torch.randn(rank, weight.shape[1], generator=generator) * scale
            weight += down @ up


def apply_full_finetune(
    model: LlamaForCausalLM, scale: float = 0.03, seed: int = 1
) -> None:
    """Add small random noise to every weight."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(noise * scale * parameter.abs().mean())


def add_massive_activations(
    model: LlamaForCausalLM,
    dims: tuple[int, ...] = (3, 17),
    ratio: float = 1600.0,
    jitter: float = 0.04,
    seed: int = 2,
) -> None:
    """Give some embedding columns a huge token-independent value."""
    generator = torch.Generator().manual_seed(seed)
    embedding = model.model.embed_tokens.weight
    with torch.no_grad():
        magnitude = embedding.abs().mean() * ratio
        for dim in dims:
            noise = torch.randn(
                embedding.shape[0], generator=generator, dtype=embedding.dtype
            )
            embedding[:, dim] = magnitude * (1 + jitter * noise)


@pytest.fixture
def model_pair() -> ModelPair:
    """A base model and a rank 8 LoRA derivative of it."""
    rank = 8
    base = build_base_model()
    candidate: LlamaForCausalLM = copy.deepcopy(base)
    apply_lora(candidate, rank)
    return ModelPair(base=base, candidate=candidate, rank=rank)
