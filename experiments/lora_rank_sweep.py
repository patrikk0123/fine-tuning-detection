"""Train LoRA adapters of known rank and check what Origin Tracer recovers.

Table 1 of the paper anonymizes its targets as [1]-[5] and never publishes the
mapping to the model names in Figures 4 and 5, so no cell of it can be checked
directly. Its ground-truth column also comes from the adapters' own configs,
which are not always right: the merged checkpoint in models/ is labelled r16 and
its weight difference is demonstrably rank 32.

Training the adapters here makes the ground truth ours — the rank is what we
set, and _measured_rank confirms it from the merged weights before the tracer
ever runs.

Usage
-----
    uv run python experiments/lora_rank_sweep.py
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from fine_tuning_detection.common import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    TransformersModel,
    free_model_memory,
)
from fine_tuning_detection.origin_tracer import (
    FullOriginTracer,
    OriginTracerConfig,
)

logger = logging.getLogger("lora_rank_sweep")

BASE_MODEL = "meta-llama/Llama-3.2-1B"
DEVICE = "mps"
# Keyed by base model: a checkpoint named "r4" means nothing without it, and
# reusing one across bases would silently compare mismatched architectures.
OUTPUT_DIR = Path("models/rank-sweep") / BASE_MODEL.split("/")[-1]
RESULTS_PATH = Path("results/lora_rank_sweep.jsonl")

# Attention only: the method assumes the MLP is untouched (paper §5.4).
ATTENTION_TARGETS = ["q_proj", "v_proj"]
# Adding o_proj should roughly double the estimate — the "O" column of Table 1.
OUTPUT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

TRAIN_STEPS = 500
BATCH_SIZE = 4
BLOCK_SIZE = 256
# Detection needs the adapter's weakest direction to clear the reconstruction
# noise floor, which is an absolute quantity. An undertrained adapter is still
# nominally rank r but too faint to see, so train hard enough that the weight
# delta is comparable to a real published fine-tune.
LEARNING_RATE = 1e-3


@dataclass
class Run:
    rank: int
    targets: list[str]

    @property
    def name(self) -> str:
        suffix = "-o" if "o_proj" in self.targets else ""
        return f"r{self.rank}{suffix}"


# Two well-separated ranks, both attention-only, mirroring the "O = x" rows of
# Table 1. Extend with Run(8/16/64, ATTENTION_TARGETS) for the full sweep, or
# Run(16, OUTPUT_TARGETS) to test the doubling the paper reports for o_proj.
RUNS = [
    Run(4, ATTENTION_TARGETS),
]


def _batches(tokenizer: AutoTokenizer) -> torch.Tensor:
    """Wikitext-2 packed into fixed-length blocks, shape [steps, batch, block]."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(line for line in dataset["text"] if line.strip())

    needed = TRAIN_STEPS * BATCH_SIZE * BLOCK_SIZE
    ids = tokenizer(text[: needed * 8], return_tensors="pt").input_ids[0][:needed]

    return ids.view(TRAIN_STEPS, BATCH_SIZE, BLOCK_SIZE)


def train_and_merge(run: Run, tokenizer: AutoTokenizer) -> Path:
    """Fine-tune a LoRA of the given rank and save the merged model."""
    destination = OUTPUT_DIR / run.name
    if destination.exists():
        logger.info(f"{run.name}: already trained, reusing {destination}")
        return destination

    logger.info(f"{run.name}: training rank {run.rank} on {run.targets}")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.float32, device_map=DEVICE
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=run.rank,
            lora_alpha=2 * run.rank,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=run.targets,
        ),
    )
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE
    )

    for step, batch in enumerate(_batches(tokenizer)):
        input_ids = batch.to(DEVICE)
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 25 == 0:
            logger.info(f"{run.name}: step {step:>3d}  loss {loss.item():.4f}")

    merged = model.merge_and_unload()
    merged.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
    logger.info(f"{run.name}: merged model saved to {destination}")

    del model, merged
    free_model_memory()

    return destination


def measured_rank(merged_path: Path) -> int:
    """The rank actually present in the merged weights, as the tracer should see it.

    Read off v_proj: with single-token inputs the attention score is constant, so
    q and k drop out of the intermediate state and only the v/o path is visible.
    """
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    candidate = AutoModelForCausalLM.from_pretrained(merged_path, dtype=torch.float32)

    base_weights, candidate_weights = base.state_dict(), candidate.state_dict()
    middle = base.config.num_hidden_layers // 2
    name = f"model.layers.{middle}.self_attn.v_proj.weight"

    difference = candidate_weights[name] - base_weights[name]
    singular_values = torch.linalg.svdvals(difference.float())
    ratios = (singular_values[:-1] / (singular_values[1:] + 1e-30)).log()

    del base, candidate

    return int(ratios.argmax()) + 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    logging.getLogger("fine_tuning_detection").setLevel(logging.WARNING)
    for noisy in ("httpx", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = []

    for run in RUNS:
        merged_path = train_and_merge(run, tokenizer)
        actual = measured_rank(merged_path)

        # 30 layers, so the paper's 10% inspects 3 — as intended. recon_steps is
        # raised past the 300 default now that keeping the best iterate makes
        # overspending the budget harmless.
        result = FullOriginTracer(
            TransformersModel(str(merged_path), DEVICE),
            TransformersModel(BASE_MODEL, DEVICE),
            OriginTracerConfig(recon_steps=800, top_layer_fraction=0.25),
        ).run()

        row = {
            "name": run.name,
            "configured_rank": run.rank,
            "targets": run.targets,
            "measured_rank": actual,
            "estimated_rank": result.estimated_rank,
            "rank_variation": result.rank_variation,
            "top_layers": result.top_layers,
            "layer_ranks": result.layer_ranks,
            "reconstruction_error": result.reconstruction_error,
        }
        rows.append(row)

        with RESULTS_PATH.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

        logger.warning(
            f"{run.name}: configured {run.rank}  in weights {actual}  "
            f"estimated {result.estimated_rank} ±{result.rank_variation}"
        )

    print(
        f"\n{'adapter':>10} {'O':>3} {'configured':>11} {'in weights':>11} {'tracer':>10}"
    )
    for row in rows:
        has_output = "yes" if "o_proj" in row["targets"] else "no"
        print(
            f"{row['name']:>10} {has_output:>3} {row['configured_rank']:>11} "
            f"{row['measured_rank']:>11} "
            f"{row['estimated_rank']:>7} ±{row['rank_variation']}"
        )


if __name__ == "__main__":
    main()
