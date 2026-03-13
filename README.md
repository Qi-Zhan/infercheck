# InferCheck

InferCheck compares two computation graphs, infers input relations, and then tries to prove equivalence with `src/main.py`.


## Setup

We assume [`uv`](https://docs.astral.sh/uv/) is installed.

```bash
uv venv
uv sync
```

## Run Existing Cases

GPT-2 example:

```bash
uv run python src/main.py \
  --f_path experiments/examples/gpt-2-70m/transformers/computation_graph.py \
  --g_path experiments/examples/gpt-2-70m/vllm/computation_graph.py \
  --relations experiments/examples/gpt-2-70m/relations.json \
  --config experiments/examples/gpt-2-70m/config.json
```

Qwen example:

```bash
uv run python src/main.py \
  --f_path experiments/examples/Qwen/Qwen2-0.5B-Instruct/transformers/computation_graph.py \
  --g_path experiments/examples/Qwen/Qwen2-0.5B-Instruct/vllm/computation_graph.py \
  --relations experiments/examples/Qwen/Qwen2-0.5B-Instruct/relations.json \
  --config experiments/examples/Qwen/Qwen2-0.5B-Instruct/config.json
```

## Replicate Experiments

`regression.sh` is the main entry point.

```bash
./regression.sh
./regression.sh --scale
./regression.sh --parallel
./regression.sh --old
./regression.sh --new
./regression.sh --all
```

Meaning:

- default: current positive examples
- `--scale`: cropped layer-by-layer scale cases
- `--parallel`: tensor-parallel comparison case
- `--old`: reproduced historical bugs
- `--new`: newly found bugs in this repo
- `--all`: run everything

Note on regression output:

- positive cases should finish with `[OK]`
- some `old` / `new` cases are expected non-equivalence cases
- for those cases, `src/main.py` is expected to report a **failure** such as
  `Failed to prove equivalence within iteration limit.`
- `regression.sh` treats that expected failure as success and prints
  `[OK] ... (expected non-equivalence)`

By default regression runs with a quieter log level. To inspect details:

```bash
LOGLEVEL=INFO ./regression.sh --all
```

## Directory Layout

- `experiments/examples/`: current positive examples
- `experiments/scale/`: cropped scale experiments
- `experiments/parallel/`: parallel graph comparison
- `experiments/old/`: reproduced historical bugs
- `experiments/new/`: bugs found with this project
