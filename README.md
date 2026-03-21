# Artifact / Reproduction Guide

This directory contains the code and instructions to reproduce the experiments in the paper. The main entry point is `regression.sh`, which runs the committed graph pairs under `experiments/` and prints either success for positive cases or expected non-equivalence for negative cases.

## Environment

- Python >= 3.11
- `uv`
- CUDA-capable PyTorch environment

The paper experiments were run on an NVIDIA A800 80GB GPU. For the full-model
positive suites in this artifact, you should have a roughly comparable GPU
budget. Smaller GPUs may still work for some reduced or negative cases, but
full reproduction of the bundled end-to-end examples is not guaranteed on
lower-memory devices.

## Install

```bash
uv venv
uv sync
```

## Reproduce Experiments

`regression.sh` is the main artifact entry point. It runs the committed graph
pairs under `experiments/` and prints either success for positive cases or
expected non-equivalence for negative cases.

## Expected Outputs

- Positive cases: `Comparison completed.`
- Negative cases: proof fails or precheck fails
- In `regression.sh`, expected negatives are reported as `[OK]`

### Table 1: Known Bugs

Run:

```bash
./regression.sh --old
```

This reproduces the results for:

- `3411_gemma`
- `590_gptj_rope`
- `16904_glm`
- `3892_commandr`
- `6220_gemma2_context`
- `18976_qwen2_vl_mapper`
- `9502_phi`
- `25888_llama4_vision`
- `3775_olmo`
- `8017_internlm2_tp`

### Table 2: New Bugs

Run:

```bash
./regression.sh --new
```

### Figure 3(a): End-to-end Verification

Run:

```bash
./regression.sh
```

Read the final `[STATS] examples` block.

### Figure 3(b): Scalability

Run:

```bash
./regression.sh --scale
```

Read the final `[STATS] scale ...` blocks for:

- Qwen
- Llama
- Mistral

### Figure 4: Parallel Rules

Run:

```bash
LOGLEVEL=INFO uv run ./src/main.py \
  --f_path experiments/parallel/computation_graph.py \
  --g_path experiments/parallel/computation_graph_rank_0_0.py experiments/parallel/computation_graph_rank_1_0.py \
  --relations experiments/parallel/relations.json \
  --config experiments/parallel/config.json \
  --max_iterations 3
```

Inspect the final `# Learned Rules:` section.

## Individual Commands

Positive example:

```bash
uv run ./src/main.py \
  --f_path experiments/examples/microsoft/Phi-3-mini-4k-instruct/transformers/computation_graph.py \
  --g_path experiments/examples/microsoft/Phi-3-mini-4k-instruct/vllm/computation_graph.py \
  --relations experiments/examples/microsoft/Phi-3-mini-4k-instruct/relations.json \
  --config experiments/examples/microsoft/Phi-3-mini-4k-instruct/config.json
```

Historical negative example:

```bash
uv run ./src/main.py \
  --f_path experiments/old/590_gptj_rope/transformers/computation_graph.py \
  --g_path experiments/old/590_gptj_rope/vllm/computation_graph.py \
  --relations experiments/old/590_gptj_rope/relations.json \
  --config experiments/old/590_gptj_rope/config.json
```

New negative example:

```bash
uv run ./src/main.py \
  --f_path experiments/new/phi_qk_layernorm/transformers/computation_graph.py \
  --g_path experiments/new/phi_qk_layernorm/vllm/computation_graph.py \
  --relations experiments/new/phi_qk_layernorm/relations.json \
  --config experiments/new/phi_qk_layernorm/config.json
```
