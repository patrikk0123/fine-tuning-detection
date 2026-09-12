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


class SingleTokenTokenizer:
    """Maps every short word to single token ID."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) > 8:
            return [1, 2]
        return [abs(hash(text)) % (VOCAB_SIZE - 1) + 1]


@dataclass
class ModelPair:
    base: LlamaForCausalLM
    candidate: LlamaForCausalLM
    rank: int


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


def _layers(model: LlamaForCausalLM) -> list[LlamaDecoderLayer]:
    return [
        layer for layer in model.model.layers if isinstance(layer, LlamaDecoderLayer)
    ]


def apply_lora(model: LlamaForCausalLM, rank: int, scale: float = 0.05) -> None:
    """Add a rank `rank` update to every layer's value projection."""
    generator = torch.Generator().manual_seed(rank)
    with torch.no_grad():
        for layer in _layers(model):
            down = torch.randn(HIDDEN_SIZE, rank, generator=generator) * scale
            up = torch.randn(rank, HIDDEN_SIZE, generator=generator) * scale
            layer.self_attn.v_proj.weight += down @ up


def add_massive_activations(
    model: LlamaForCausalLM,
    dims: tuple[int, ...] = (3, 17),
    ratio: float = 1600.0,
    jitter: float = 0.04,
    seed: int = 1,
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


def obfuscate_attention(model: LlamaForCausalLM, seed: int = 2) -> None:
    """Reorder v_proj and o_proj the same way, so the layer output is unchanged."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in _layers(model):
            permutation = torch.cat(
                [
                    torch.randperm(HEAD_DIM, generator=generator) + head * HEAD_DIM
                    for head in range(NUM_HEADS)
                ]
            )
            attention = layer.self_attn
            attention.v_proj.weight.copy_(attention.v_proj.weight[permutation, :])
            attention.o_proj.weight.copy_(attention.o_proj.weight[:, permutation])


def obfuscate_mlp(model: LlamaForCausalLM, seed: int = 3) -> None:
    """Reorder gate_proj, up_proj and down_proj the same way, so the layer output is unchanged."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in _layers(model):
            width = layer.mlp.gate_proj.out_features
            permutation = torch.randperm(width, generator=generator)
            layer.mlp.gate_proj.weight.copy_(layer.mlp.gate_proj.weight[permutation, :])
            layer.mlp.up_proj.weight.copy_(layer.mlp.up_proj.weight[permutation, :])
            layer.mlp.down_proj.weight.copy_(layer.mlp.down_proj.weight[:, permutation])


def scale_attention(model: LlamaForCausalLM, factor: float = 4.0) -> None:
    """Scale v_proj up and o_proj down, output-preserving rewrite."""
    with torch.no_grad():
        for layer in _layers(model):
            layer.self_attn.v_proj.weight *= factor
            layer.self_attn.o_proj.weight /= factor


@pytest.fixture
def tokenizer() -> SingleTokenTokenizer:
    return SingleTokenTokenizer()


@pytest.fixture
def model_pair() -> ModelPair:
    """A base model and its rank8 LoRA derivative."""
    rank = 8
    base = build_base_model()
    candidate = copy.deepcopy(base)
    apply_lora(candidate, rank)
    return ModelPair(base=base, candidate=candidate, rank=rank)
