"""Output-preserving rewrites of a model's weights.

Each one changes the weight matrices without changing what the model
computes, so a detector that reads weights sees a different model while a
detector that reads behaviour sees the same one.
"""

import torch
from transformers import LlamaForCausalLM

from .models import HEAD_DIM, NUM_HEADS, llama_layers


def obfuscate_attention(model: LlamaForCausalLM, seed: int = 3) -> None:
    """Reorder v_proj and o_proj the same way, so the layer output is unchanged."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in llama_layers(model):
            permutation = torch.cat(
                [
                    torch.randperm(HEAD_DIM, generator=generator) + head * HEAD_DIM
                    for head in range(NUM_HEADS)
                ]
            )
            attention = layer.self_attn
            attention.v_proj.weight.copy_(attention.v_proj.weight[permutation, :])
            attention.o_proj.weight.copy_(attention.o_proj.weight[:, permutation])


def obfuscate_mlp(model: LlamaForCausalLM, seed: int = 4) -> None:
    """Reorder gate_proj, up_proj and down_proj the same way, so the layer output is unchanged."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in llama_layers(model):
            width = layer.mlp.gate_proj.out_features
            permutation = torch.randperm(width, generator=generator)
            layer.mlp.gate_proj.weight.copy_(layer.mlp.gate_proj.weight[permutation, :])
            layer.mlp.up_proj.weight.copy_(layer.mlp.up_proj.weight[permutation, :])
            layer.mlp.down_proj.weight.copy_(layer.mlp.down_proj.weight[:, permutation])


def scale_attention(model: LlamaForCausalLM, factor: float = 4.0) -> None:
    """Scale v_proj up and o_proj down, output-preserving rewrite."""
    with torch.no_grad():
        for layer in llama_layers(model):
            layer.self_attn.v_proj.weight *= factor
            layer.self_attn.o_proj.weight /= factor
