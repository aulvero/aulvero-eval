#!/usr/bin/env bash
# Evaluate an Aulvero Instruct model (and optionally its Base model) on one 4-GPU node.
#
#   ./run_eval.sh <instruct_dir> [base_dir] [out_dir]
#
# Model folders are Hugging Face exports (aulvero-train/scripts/export_hf.py). Suites run in
# parallel, one per GPU, with lm-evaluation-harness; results land in <out_dir>/<suite>/ and
# a summary table in <out_dir>/summary.md. Set LIMIT=20 for a quick smoke test.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTRUCT="${1:?usage: run_eval.sh <instruct_dir> [base_dir] [out_dir]}"
BASE="${2:-}"
OUT="${3:-$HERE/results/$(basename "$INSTRUCT")}"
mkdir -p "$OUT"
# transformers >= 5 fetches "hub kernels" by default, which fails offline on compute nodes.
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
# One GPU per suite. On ROCm, HIP_VISIBLE_DEVICES alone (setting CUDA_VISIBLE_DEVICES too
# would filter the already-filtered list a second time and hide the GPU).
if command -v rocm-smi > /dev/null; then GPU_VAR=HIP_VISIBLE_DEVICES; else GPU_VAR=CUDA_VISIBLE_DEVICES; fi
LIMIT_ARG=()
[[ -n "${LIMIT:-}" ]] && LIMIT_ARG=(--limit "$LIMIT")

EN_MC="arc_easy,arc_challenge,hellaswag,piqa,winogrande,openbookqa"
FR_MC="french_bench_arc_challenge,french_bench_hellaswag,belebele_fra_Latn,xwinograd_fr,french_bench_grammar,french_bench_vocab"

run() {  # gpu suite model tasks extra-args...
  local gpu="$1" suite="$2" model="$3" tasks="$4"; shift 4
  [[ -d "$model" ]] || return 0
  env "$GPU_VAR=$gpu" lm_eval --model hf \
    --model_args "pretrained=$model,dtype=bfloat16" --tasks "$tasks" --batch_size auto:4 \
    --output_path "$OUT/$suite" "${LIMIT_ARG[@]}" "$@" > "$OUT/$suite.log" 2>&1
  echo "$suite: exit $?"
}

# GPU 0: instruct multiple choice (EN + FR); GPU 1: base multiple choice;
# GPU 2: IFEval (chat template); GPU 3: GSM8K 5-shot (chat, multi-turn few-shot) + chat samples.
run 0 instruct-mc "$INSTRUCT" "$EN_MC,$FR_MC" &
[[ -n "$BASE" ]] && run 1 base-mc "$BASE" "$EN_MC,$FR_MC" &
run 2 instruct-ifeval "$INSTRUCT" ifeval --apply_chat_template --gen_kwargs max_gen_toks=768 &
GSM_LIMIT=()
[[ -z "${LIMIT:-}" ]] && GSM_LIMIT=(--limit 500)
( run 3 instruct-gsm8k "$INSTRUCT" gsm8k --num_fewshot 5 --apply_chat_template --fewshot_as_multiturn \
    "${GSM_LIMIT[@]}"
  env "$GPU_VAR=3" python "$HERE/aulvero_eval/chat_samples.py" "$INSTRUCT" \
    --output "$OUT/chat_samples.md" > "$OUT/chat_samples.log" 2>&1; echo "chat samples: exit $?" ) &
wait
python "$HERE/aulvero_eval/summarize.py" "$OUT" | tee "$OUT/summary.md"
