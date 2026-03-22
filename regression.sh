#!/bin/bash

set -euo pipefail

REGRESSION_LOGLEVEL="${LOGLEVEL:-WARNING}"

RUN_ALL=0
RUN_SCALE_ONLY=0
RUN_OLD_ONLY=0
RUN_NEW_ONLY=0
RUN_PARALLEL_ONLY=0
SHOW_RULES=0
COLLECT_SCALE_STATS=0
COLLECT_EXAMPLE_STATS=0
declare -A SCALE_QWEN_LAYER_SECONDS=()
declare -A SCALE_LLAMA_LAYER_SECONDS=()
declare -A SCALE_MISTRAL_LAYER_SECONDS=()
declare -A EXAMPLE_SECONDS=()
SCALE_LAYERS=(2 6 10 14 18 22)

usage() {
	cat <<'EOF'
Usage: ./regression.sh [--scale | --parallel | --old | --new | --all]

Options:
  --scale    Run only the scale regression suite.
  --parallel Run only the parallel regression suite.
  --old      Run only the reprodcued regression suite.
  --new      Run only the new regression suite.
  --all      Run the examples, scale, parallel, old, and new suites.
  --rules    Show only learned-rule lines from successful runs.
  -h      Show this help message.
EOF
}

run_main() {
	if [[ "$SHOW_RULES" -eq 1 ]]; then
		LOGLEVEL="$REGRESSION_LOGLEVEL" uv run ./src/main.py "$@" 2>&1 | \
			tee >(rg --line-buffered "# Learned Rules:|Rule [0-9]+ " >&2) >/dev/null
	else
		LOGLEVEL="$REGRESSION_LOGLEVEL" uv run ./src/main.py "$@"
	fi
}

record_scale_case() {
	local name="$1"
	local elapsed="$2"
	local layer_name="${name##*/}"
	if [[ "$name" == scale/Qwen/* ]]; then
		SCALE_QWEN_LAYER_SECONDS["$layer_name"]="$elapsed"
	elif [[ "$name" == scale/meta-llama/* ]]; then
		SCALE_LLAMA_LAYER_SECONDS["$layer_name"]="$elapsed"
	elif [[ "$name" == scale/mistralai/* ]]; then
		SCALE_MISTRAL_LAYER_SECONDS["$layer_name"]="$elapsed"
	fi
}

record_example_case() {
	local name="$1"
	local elapsed="$2"
	if [[ "$name" == examples/* ]]; then
		EXAMPLE_SECONDS["$name"]="$elapsed"
	fi
}

print_scale_group_stats() {
	local label="$1"
	local array_name="$2"
	local layer
	declare -n group_stats="$array_name"

	echo "[STATS] scale $label"
	for layer in "${SCALE_LAYERS[@]}"; do
		local layer_name="layer-$layer"
		if [[ -n "${group_stats[$layer_name]:-}" ]]; then
			echo "[STATS]   $layer_name: ${group_stats[$layer_name]}s"
		fi
	done
}

print_scale_stats() {
	echo ""
	print_scale_group_stats "Qwen" SCALE_QWEN_LAYER_SECONDS
	print_scale_group_stats "llama" SCALE_LLAMA_LAYER_SECONDS
	print_scale_group_stats "Mistral" SCALE_MISTRAL_LAYER_SECONDS
}

print_example_stats() {
	echo ""
	echo "[STATS] examples"
	local name
	for name in \
		"examples/gpt-2-70m" \
		"examples/Qwen/Qwen2-0.5B-Instruct" \
		"examples/meta-llama/Meta-Llama-3-8B" \
		"examples/microsoft/Phi-3-mini-4k-instruct" \
		"examples/mistralai/Mistral-Nemo-Instruct-2407"; do
		if [[ -n "${EXAMPLE_SECONDS[$name]:-}" ]]; then
			echo "[STATS]   ${name#examples/}: ${EXAMPLE_SECONDS[$name]}s"
		fi
	done
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--scale)
			RUN_SCALE_ONLY=1
			shift
			;;
		--all)
			RUN_ALL=1
			shift
			;;
		--parallel)
			RUN_PARALLEL_ONLY=1
			shift
			;;
		--rules)
			SHOW_RULES=1
			shift
			;;
		--old)
			RUN_OLD_ONLY=1
			shift
			;;
		--new)
			RUN_NEW_ONLY=1
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			echo "Unknown argument: $1" >&2
			usage >&2
			exit 1
			;;
	esac
done

if [[ "$SHOW_RULES" -eq 1 ]]; then
	case "$REGRESSION_LOGLEVEL" in
		WARNING|ERROR|CRITICAL)
			REGRESSION_LOGLEVEL="INFO"
			;;
	esac
fi

run_case() {
	local name="$1"
	local f_path="$2"
	local g_path="$3"
	local relations="$4"
	local config="${5:-}"
	local started_at
	local ended_at
	local elapsed

	echo "[RUN] $name"
	started_at=$(python - <<'PY'
import time
print(f"{time.time():.6f}")
PY
)
	if [[ -n "$config" ]]; then
		run_main --f_path "$f_path" --g_path "$g_path" --relations "$relations" --config "$config"
	else
		run_main --f_path "$f_path" --g_path "$g_path" --relations "$relations"
	fi
	ended_at=$(python - <<'PY'
import time
print(f"{time.time():.6f}")
PY
)
	elapsed=$(python - "$started_at" "$ended_at" <<'PY'
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{end - start:.2f}")
PY
	)
	echo "[OK]  $name"
	if [[ "$COLLECT_SCALE_STATS" -eq 1 ]]; then
		record_scale_case "$name" "$elapsed"
	fi
	if [[ "$COLLECT_EXAMPLE_STATS" -eq 1 ]]; then
		record_example_case "$name" "$elapsed"
	fi
}

run_negative_case() {
	local name="$1"
	local f_path="$2"
	local g_path="$3"
	local relations="$4"
	local config="${5:-}"
	echo "[RUN] $name"
	if [[ -n "$config" ]]; then
		if run_main --f_path "$f_path" --g_path "$g_path" --relations "$relations" --config "$config"; then
			echo "[FAIL] $name unexpectedly proved equivalence" >&2
			exit 1
		fi
	else
		if run_main --f_path "$f_path" --g_path "$g_path" --relations "$relations"; then
			echo "[FAIL] $name unexpectedly proved equivalence" >&2
			exit 1
		fi
	fi
	echo "[OK]  $name (expected non-equivalence)"
}

run_case_multi_g() {
	local name="$1"
	local f_path="$2"
	local relations="$3"
	local config="$4"
	shift 4
	local -a g_paths=("$@")
	echo "[RUN] $name"
	run_main \
		--f_path "$f_path" \
		--g_path "${g_paths[@]}" \
		--relations "$relations" \
		--config "$config"
	echo "[OK]  $name"
}

run_negative_case_multi_g() {
	local name="$1"
	local f_path="$2"
	local relations="$3"
	local config="$4"
	shift 4
	local -a g_paths=("$@")
	echo "[RUN] $name"
	if run_main \
		--f_path "$f_path" \
		--g_path "${g_paths[@]}" \
		--relations "$relations" \
		--config "$config"; then
		echo "[FAIL] $name unexpectedly proved equivalence" >&2
		exit 1
	fi
	echo "[OK]  $name (expected non-equivalence)"
}

run_parallel_case() {
	local name="$1"
	local relations="$2"
	local config="$3"
	shift 3
	local -a g_paths=("$@")
	echo "[RUN] $name"
	run_main \
		--f_path "experiments/parallel/computation_graph.py" \
		--g_path "${g_paths[@]}" \
		--relations "$relations" \
		--config "$config" \
		--max_iterations 3
	echo "[OK]  $name"
}

run_scale_model_suite() {
	local name_prefix="$1"
	local root_dir="$2"
	local layer

	for layer in "${SCALE_LAYERS[@]}"; do
		local layer_dir="$root_dir/layer-$layer"
		run_case \
			"$name_prefix/layer-$layer" \
			"$layer_dir/transformers/computation_graph.py" \
			"$layer_dir/vllm/computation_graph.py" \
			"$layer_dir/relations.json" \
			"$layer_dir/config.json"
	done
}

run_scale_suite() {
	local qwen_dir="experiments/scale/Qwen/Qwen2-0.5B-Instruct"
	local llama_dir="experiments/scale/meta-llama/Meta-Llama-3-8B"
	local mistral_dir="experiments/scale/mistralai/Mistral-Nemo-Instruct-2407"

	run_scale_model_suite "scale/Qwen/Qwen2-0.5B-Instruct" "$qwen_dir"
	run_scale_model_suite "scale/meta-llama/Meta-Llama-3-8B" "$llama_dir"
	run_scale_model_suite "scale/mistralai/Mistral-Nemo-Instruct-2407" "$mistral_dir"
}

run_examples_suite() {
	run_case \
		"examples/gpt-2-70m" \
		"experiments/examples/gpt-2-70m/transformers/computation_graph.py" \
		"experiments/examples/gpt-2-70m/vllm/computation_graph.py" \
		"experiments/examples/gpt-2-70m/relations.json" \
		"experiments/examples/gpt-2-70m/config.json"
	run_case \
		"examples/Qwen/Qwen2-0.5B-Instruct" \
		"experiments/examples/Qwen/Qwen2-0.5B-Instruct/transformers/computation_graph.py" \
		"experiments/examples/Qwen/Qwen2-0.5B-Instruct/vllm/computation_graph.py" \
		"experiments/examples/Qwen/Qwen2-0.5B-Instruct/relations.json" \
		"experiments/examples/Qwen/Qwen2-0.5B-Instruct/config.json"
	run_case \
		"examples/meta-llama/Meta-Llama-3-8B" \
		"experiments/examples/meta-llama/Meta-Llama-3-8B/transformers/computation_graph.py" \
		"experiments/examples/meta-llama/Meta-Llama-3-8B/vllm/computation_graph.py" \
		"experiments/examples/meta-llama/Meta-Llama-3-8B/relations.json" \
		"experiments/examples/meta-llama/Meta-Llama-3-8B/config.json"
	run_case \
		"examples/microsoft/Phi-3-mini-4k-instruct" \
		"experiments/examples/microsoft/Phi-3-mini-4k-instruct/transformers/computation_graph.py" \
		"experiments/examples/microsoft/Phi-3-mini-4k-instruct/vllm/computation_graph.py" \
		"experiments/examples/microsoft/Phi-3-mini-4k-instruct/relations.json" \
		"experiments/examples/microsoft/Phi-3-mini-4k-instruct/config.json"
	run_case \
		"examples/mistralai/Mistral-Nemo-Instruct-2407" \
		"experiments/examples/mistralai/Mistral-Nemo-Instruct-2407/transformers/computation_graph.py" \
		"experiments/examples/mistralai/Mistral-Nemo-Instruct-2407/vllm/computation_graph.py" \
		"experiments/examples/mistralai/Mistral-Nemo-Instruct-2407/relations.json" \
		"experiments/examples/mistralai/Mistral-Nemo-Instruct-2407/config.json"
}

run_old_suite() {
	run_negative_case \
		"experiments/old/3411_gemma" \
		"experiments/old/3411_gemma/transformers/computation_graph.py" \
		"experiments/old/3411_gemma/vllm/computation_graph.py" \
		"experiments/old/3411_gemma/relations.json" \
		"experiments/old/3411_gemma/config.json"
	run_negative_case \
		"experiments/old/590_gptj_rope" \
		"experiments/old/590_gptj_rope/transformers/computation_graph.py" \
		"experiments/old/590_gptj_rope/vllm/computation_graph.py" \
		"experiments/old/590_gptj_rope/relations.json" \
		"experiments/old/590_gptj_rope/config.json"
	run_negative_case \
		"experiments/old/16904_glm" \
		"experiments/old/16904_glm/transformers/computation_graph.py" \
		"experiments/old/16904_glm/vllm/computation_graph.py" \
		"experiments/old/16904_glm/relations.json" \
		"experiments/old/16904_glm/config.json"
	run_negative_case \
		"experiments/old/3892_commandr" \
		"experiments/old/3892_commandr/transformers/computation_graph.py" \
		"experiments/old/3892_commandr/vllm/computation_graph.py" \
		"experiments/old/3892_commandr/relations.json" \
		"experiments/old/3892_commandr/config.json"
	run_negative_case \
		"experiments/old/6220_gemma2_context" \
		"experiments/old/6220_gemma2_context/transformers/computation_graph.py" \
		"experiments/old/6220_gemma2_context/vllm/computation_graph.py" \
		"experiments/old/6220_gemma2_context/relations.json" \
		"experiments/old/6220_gemma2_context/config.json"
	run_negative_case \
		"experiments/old/18976_qwen2_vl_mapper" \
		"experiments/old/18976_qwen2_vl_mapper/transformers/computation_graph.py" \
		"experiments/old/18976_qwen2_vl_mapper/vllm/computation_graph.py" \
		"experiments/old/18976_qwen2_vl_mapper/relations.json" \
		"experiments/old/18976_qwen2_vl_mapper/config.json"
	run_negative_case \
		"experiments/old/9502_phi" \
		"experiments/old/9502_phi/transformers/computation_graph.py" \
		"experiments/old/9502_phi/vllm/computation_graph.py" \
		"experiments/old/9502_phi/relations.json" \
		"experiments/old/9502_phi/config.json"
	run_negative_case \
		"experiments/old/25888_llama4_vision" \
		"experiments/old/25888_llama4_vision/transformers/computation_graph.py" \
		"experiments/old/25888_llama4_vision/vllm/computation_graph.py" \
		"experiments/old/25888_llama4_vision/relations.json" \
		"experiments/old/25888_llama4_vision/config.json"
	run_negative_case_multi_g \
		"experiments/old/3775_olmo/tp1_vs_tp2_buggy" \
		"experiments/old/3775_olmo/tp1_fixed/computation_graph.py" \
		"experiments/old/3775_olmo/tp1_vs_tp2_buggy_relations.json" \
		"experiments/old/3775_olmo/config.json" \
		"experiments/old/3775_olmo/tp2_buggy/computation_graph_rank_0_0.py" \
		"experiments/old/3775_olmo/tp2_buggy/computation_graph_rank_1_0.py"
	run_negative_case_multi_g \
		"experiments/old/8017_internlm2_tp/tp1_vs_tp2_buggy" \
		"experiments/old/8017_internlm2_tp/tp1_fixed/computation_graph.py" \
		"experiments/old/8017_internlm2_tp/tp1_vs_tp2_buggy_relations.json" \
		"experiments/old/8017_internlm2_tp/config.json" \
		"experiments/old/8017_internlm2_tp/tp2_buggy/computation_graph_rank_0_0.py" \
		"experiments/old/8017_internlm2_tp/tp2_buggy/computation_graph_rank_1_0.py"
}

run_new_suite() {
	run_negative_case \
		"experiments/new/44380" \
		"experiments/new/44380/eager/transformers/computation_graph.py" \
		"experiments/new/44380/sdpa/transformers/computation_graph.py" \
		"experiments/new/44380/relations.json" \
		"experiments/new/44380/config.json"
	run_negative_case \
		"experiments/new/35402" \
		"experiments/new/35402/transformers/computation_graph.py" \
		"experiments/new/35402/vllm/computation_graph.py" \
		"experiments/new/35402/relations.json" \
		"experiments/new/35402/config.json"
	run_negative_case \
		"experiments/new/36565_bigcode_tiny" \
		"experiments/new/36565_bigcode_tiny/transformers/computation_graph.py" \
		"experiments/new/36565_bigcode_tiny/vllm/computation_graph.py" \
		"experiments/new/36565_bigcode_tiny/relations.json" \
		"experiments/new/36565_bigcode_tiny/config.json"
	run_negative_case \
		"experiments/new/olmoe_norm_topk_prob" \
		"experiments/new/olmoe_norm_topk_prob/transformers/computation_graph.py" \
		"experiments/new/olmoe_norm_topk_prob/vllm/computation_graph.py" \
		"experiments/new/olmoe_norm_topk_prob/relations.json" \
		"experiments/new/olmoe_norm_topk_prob/config.json"
	run_negative_case \
		"experiments/new/olmoe_clip_qkv_prefix" \
		"experiments/new/olmoe_clip_qkv_prefix/transformers/computation_graph.py" \
		"experiments/new/olmoe_clip_qkv_prefix/vllm/computation_graph.py" \
		"experiments/new/olmoe_clip_qkv_prefix/relations.json" \
		"experiments/new/olmoe_clip_qkv_prefix/config.json"
	run_negative_case \
		"experiments/new/phimoe_router_jitter" \
		"experiments/new/phimoe_router_jitter/transformers/computation_graph.py" \
		"experiments/new/phimoe_router_jitter/vllm/computation_graph.py" \
		"experiments/new/phimoe_router_jitter/relations.json" \
		"experiments/new/phimoe_router_jitter/config.json"
	run_negative_case \
		"experiments/new/phi_qk_layernorm" \
		"experiments/new/phi_qk_layernorm/transformers/computation_graph.py" \
		"experiments/new/phi_qk_layernorm/vllm/computation_graph.py" \
		"experiments/new/phi_qk_layernorm/relations.json" \
		"experiments/new/phi_qk_layernorm/config.json"
	run_negative_case \
		"experiments/new/qwen1_logn_attn_official_long" \
		"experiments/new/qwen1_logn_attn_official_long/transformers/computation_graph.py" \
		"experiments/new/qwen1_logn_attn_official_long/vllm/computation_graph.py" \
		"experiments/new/qwen1_logn_attn_official_long/relations.json" \
		"experiments/new/qwen1_logn_attn_official_long/config.json"
	run_negative_case \
		"experiments/new/jais_learned_alibi_conflict" \
		"experiments/new/jais_learned_alibi_conflict/transformers/computation_graph.py" \
		"experiments/new/jais_learned_alibi_conflict/vllm/computation_graph.py" \
		"experiments/new/jais_learned_alibi_conflict/relations.json" \
		"experiments/new/jais_learned_alibi_conflict/config.json"
}

run_parallel_suite() {
	run_parallel_case \
		"parallel/gpt-2-2way" \
		"experiments/parallel/relations.json" \
		"experiments/parallel/config.json" \
		"experiments/parallel/computation_graph_rank_0_0.py" \
		"experiments/parallel/computation_graph_rank_1_0.py"
}

if [[ "$RUN_SCALE_ONLY" -eq 1 ]]; then
	COLLECT_SCALE_STATS=1
	run_scale_suite
	print_scale_stats
elif [[ "$RUN_PARALLEL_ONLY" -eq 1 ]]; then
	run_parallel_suite
elif [[ "$RUN_OLD_ONLY" -eq 1 ]]; then
	run_old_suite
elif [[ "$RUN_NEW_ONLY" -eq 1 ]]; then
	run_new_suite
elif [[ "$RUN_ALL" -eq 1 ]]; then
	COLLECT_EXAMPLE_STATS=1
	run_examples_suite
	print_example_stats
	COLLECT_SCALE_STATS=1
	run_scale_suite
	print_scale_stats
	run_parallel_suite
	run_old_suite
	run_new_suite
else
	COLLECT_EXAMPLE_STATS=1
	run_examples_suite
	print_example_stats
fi
