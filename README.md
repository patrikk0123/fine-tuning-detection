# Fine-tuning Detection

Fine-tuning detection and model provenance toolset.

| Method                   | CLI                   | Access    | Signal      | Decides               |
| ------------------------ | --------------------- | --------- | ----------- | --------------------- |
| Model Similarity         | `similarity.py`       | white-box | activations | similarity score      |
| Origin Tracer            | `origin_tracer.py`    | gray-box  | activations | LoRA rank             |
| Model Provenance Testing | `model_provenance.py` | black-box | first token | derived / not derived |
| MoTHer                   | `mother.py`           | white-box | weights     | model tree            |

## Install

```bash
uv sync
```

## Usage

Four CLIs can be run directly, or through `main.py`, which exposes them as subcommands.

Use `-h` / `--help` to list each method's options.

Configuration can be passed directly using CLI options, or by loading a YAML file (by default loaded from `configs/`, can be changed using `--config-path`).

```bash
# Model Similarity
uv run similarity.py HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-135M-Instruct --device cpu

# Origin Tracer
uv run origin_tracer.py HuggingFaceTB/SmolLM2-135M hfm8tr/smollm2-135m-smoltalk-lora --adapter --device cpu

# Model Provenance Testing
uv run model_provenance.py HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-135M-Instruct openai-community/gpt2 EleutherAI/pythia-160m --device cpu

# Model Provenance Testing on API models ("provider:model[?key=value&...]")
uv run model_provenance.py mlx:Qwen/Qwen2.5-0.5B mlx:Qwen/Qwen2.5-Coder-0.5B mlx:HuggingFaceTB/SmolLM2-360M mlx:openai-community/gpt2

# MoTHer
uv run mother.py HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-135M-Instruct HuggingFaceTB/SmolLM-135M --device cpu
```

## Container

Methods can be run in a container (Podman).

```bash
cp .env.example .env # specify HF_TOKEN
podman compose build
podman compose run --rm ftd origin_tracer.py HuggingFaceTB/SmolLM2-135M hfm8tr/smollm2-135m-smoltalk-lora --adapter --device cpu
```

Models are cached in `./hf_cache`. Outputs go
to `./logs` and `./results`. For GPU use, uncomment `devices` in `compose.yaml`.

## Tests

```bash
uv run pytest           # fast tests
uv run pytest -m slow   # only the slow ones which load real models
uv run pytest -m ""     # everything
```

## Layout

```
src/fine_tuning_detection/
├── common/
├── similarity/
├── origin_tracer/
├── model_provenance/
└── mother/
configs/
data/
scripts/
results/
tests/
```
