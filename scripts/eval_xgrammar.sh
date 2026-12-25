#!/bin/bash
# XGrammar eval: inference + NEST-Bench metrics, defaults from a YAML config.
# Example: ./scripts/eval_xgrammar.sh schema configs/eval/xgrammar_qwen3_5_4b.yaml

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <mode> [config] [wandb_run] [-- extra args ...]" >&2
    echo "  mode: schema | json | none" >&2
    exit 1
fi

MODE="$1"
shift

case "$MODE" in
    schema|json|none) ;;
    *)
        echo "error: mode must be one of schema | json | none (got: $MODE)" >&2
        exit 1
        ;;
esac

CONFIG_FILE="configs/eval/xgrammar_qwen3_5_4b.yaml"
WANDB_RUN=""
EXTRA_ARGS=()

POSITIONAL=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then
        shift
        EXTRA_ARGS=("$@")
        break
    fi
    POSITIONAL+=("$1")
    shift
done

if [ ${#POSITIONAL[@]} -ge 1 ]; then
    CONFIG_FILE="${POSITIONAL[0]}"
fi
if [ ${#POSITIONAL[@]} -ge 2 ]; then
    WANDB_RUN="${POSITIONAL[1]}"
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "error: config file not found: $CONFIG_FILE" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Quote YAML values as shell literals for eval.
read_cfg_vars() {
    python - "$CONFIG_FILE" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)

for key in (
    "model", "adapter", "torch_dtype",
    "dataset",
    "schema_path",
    "max_new_tokens", "max_input_tokens",
    "temperature", "top_p", "top_k", "seed",
):
    val = fmt(cfg.get(key, ""))
    esc = val.replace("'", "'\\''")
    print(f"CFG_{key.upper()}='{esc}'")
PY
}

CFG_VARS=$(read_cfg_vars)
eval "$CFG_VARS"
source "$SCRIPT_DIR/setup_env.sh"
# Use the same local base snapshot as eval.sh, including for temporary merges.
CFG_MODEL="${MODEL_PATH:-$CFG_MODEL}"

# Keep inference, scoring and timing on the same run, including --output=PATH.
MODEL_BASENAME="$(basename "${CFG_ADAPTER:-$CFG_MODEL}")"
OUTPUT_PATH="eval_results_xgrammar/${MODE}/${MODEL_BASENAME}/generations.jsonl"
INFER_OVERRIDES=()
REFERENCE_LIMIT=""
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
    case "${EXTRA_ARGS[$i]}" in
        --dataset|--limit)
            flag="${EXTRA_ARGS[$i]}"
            i=$((i+1))
            value="${EXTRA_ARGS[$i]:?missing dataset or limit}"
            if [[ "$flag" == --dataset ]]; then
                CFG_DATASET="$value"
            else
                REFERENCE_LIMIT="$value"
            fi
            ;;
        --dataset=*) CFG_DATASET="${EXTRA_ARGS[$i]#*=}" ;;
        --limit=) echo "Missing value for --limit" >&2; exit 1 ;;
        --limit=*) REFERENCE_LIMIT="${EXTRA_ARGS[$i]#*=}" ;;
        --output)
            i=$((i+1))
            OUTPUT_PATH="${EXTRA_ARGS[$i]:?missing output path}"
            ;;
        --output=*) OUTPUT_PATH="${EXTRA_ARGS[$i]#*=}" ;;
        --model|--model=*|--adapter|--adapter=*|--mode|--mode=*)
            echo "Use the mode argument and set model/adapter in the YAML config." >&2
            exit 1
            ;;
        *) INFER_OVERRIDES+=("${EXTRA_ARGS[$i]}") ;;
    esac
done
if [[ -z "$OUTPUT_PATH" ]]; then
    echo "Empty --output path" >&2
    exit 1
fi
OUTPUT_DIR="$(dirname "$OUTPUT_PATH")"
mkdir -p "$OUTPUT_DIR"
METRICS_PATH=$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).with_suffix(".metrics.json"))' "$OUTPUT_PATH")
for previous in "$OUTPUT_PATH" "$METRICS_PATH" "$OUTPUT_DIR/throughput.json"; do
    if [[ -e "$previous" ]]; then
        echo "Existing evaluation output: $previous. Use -- --output in a fresh directory." >&2
        exit 1
    fi
done

GPU_MEM_LOG=""
NVSMI_PID=""
MERGE_TMP=""
stop_monitor() {
    if [[ -n "$NVSMI_PID" ]]; then
        kill "$NVSMI_PID" 2>/dev/null || true
        wait "$NVSMI_PID" 2>/dev/null || true
        NVSMI_PID=""
    fi
}
cleanup() {
    stop_monitor
    if [[ -n "$GPU_MEM_LOG" ]]; then rm -f -- "$GPU_MEM_LOG"; fi
    if [[ -n "$MERGE_TMP" ]]; then rm -rf -- "$MERGE_TMP"; fi
}
trap cleanup EXIT

# A checkpoint basename cannot identify the base or the adapter weights.
# Use a private temporary merge. A pre-merged model can be set directly in YAML.
if [[ -n "$CFG_ADAPTER" ]]; then
    MERGED_BASE_DIR="${MERGED_LOCAL_DIR:-/app/merged}"
    mkdir -p "$MERGED_BASE_DIR"
    MERGE_TMP=$(mktemp -d "$MERGED_BASE_DIR/xgrammar.XXXXXXXX")
    swift export \
        --model "$CFG_MODEL" \
        --adapters "$CFG_ADAPTER" \
        --merge_lora true \
        --output_dir "$MERGE_TMP/model" \
        --use_hf true
    CFG_MODEL="$MERGE_TMP/model"
fi

INFER_ARGS=(
    --mode "$MODE"
    --model "$CFG_MODEL"
    --dataset "$CFG_DATASET"
    --output "$OUTPUT_PATH"
    --max-new-tokens "$CFG_MAX_NEW_TOKENS"
    --max-input-tokens "$CFG_MAX_INPUT_TOKENS"
    --temperature "$CFG_TEMPERATURE"
    --top-p "$CFG_TOP_P"
    --top-k "$CFG_TOP_K"
    --seed "$CFG_SEED"
    --torch-dtype "$CFG_TORCH_DTYPE"
)

if [[ -n "$REFERENCE_LIMIT" ]]; then
    INFER_ARGS+=(--limit "$REFERENCE_LIMIT")
fi

if [ "$MODE" = "schema" ]; then
    INFER_ARGS+=(--schema-path "$CFG_SCHEMA_PATH")
fi

if [ ${#INFER_OVERRIDES[@]} -gt 0 ]; then
    INFER_ARGS+=("${INFER_OVERRIDES[@]}")
fi

echo "=============================================="
echo "  XGrammar eval (SGLang backend)"
echo "=============================================="
echo "  mode    : $MODE"
echo "  config  : $CONFIG_FILE"
echo "  model   : $CFG_MODEL"
echo "  dataset : $CFG_DATASET"
echo "  output  : $OUTPUT_PATH"
[ "$MODE" = "schema" ] && echo "  schema  : $CFG_SCHEMA_PATH"
[ -n "$WANDB_RUN" ] && echo "  wandb   : $WANDB_RUN"
echo "=============================================="

INFER_START=$(python -c "import time; print(time.time())")

GPU_MEM_LOG=$(mktemp "${TMPDIR:-/tmp}/gpu-mem-xgrammar.XXXXXXXX")
# Skip memory polling on unmasked multi-GPU hosts to exclude unrelated jobs.
GPU_SELECTION="${CUDA_VISIBLE_DEVICES:-}"
if command -v nvidia-smi >/dev/null && [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    GPU_SELECTION=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
    if [[ ! "$GPU_SELECTION" =~ ^[0-9]+$ ]]; then
        echo "[WARN] Set CUDA_VISIBLE_DEVICES to measure peak GPU memory." >&2
        GPU_SELECTION=""
    fi
fi
if command -v nvidia-smi >/dev/null && [[ -n "$GPU_SELECTION" && "$GPU_SELECTION" != -1 ]]; then
    nvidia-smi --id="$GPU_SELECTION" --query-gpu=memory.used \
        --format=csv,noheader,nounits \
        -l 1 \
        > "$GPU_MEM_LOG" 2>/dev/null &
    NVSMI_PID=$!
fi

python -m depth.inference.xgrammar_sglang "${INFER_ARGS[@]}"

INFER_END=$(python -c "import time; print(time.time())")
INFER_ELAPSED=$(python -c "print($INFER_END - $INFER_START)")
echo "[INFO] infer elapsed: ${INFER_ELAPSED} sec"

stop_monitor
GPU_MEM_PEAK_GB=""
if [ -s "$GPU_MEM_LOG" ]; then
    GPU_MEM_PEAK_GB=$(awk '/^[0-9]+$/ {found=1; if($1>m) m=$1} END {if(found) printf "%.3f", m/1024}' "$GPU_MEM_LOG")
    [[ -z "$GPU_MEM_PEAK_GB" ]] || echo "[INFO] GPU memory peak: $GPU_MEM_PEAK_GB GB"
fi

echo ""
echo "=============================================="
echo "  metrics computation"
echo "=============================================="

METRICS_ARGS=("$OUTPUT_PATH" --output "$METRICS_PATH" --reference "$CFG_DATASET")
if [[ -n "$REFERENCE_LIMIT" ]]; then
    METRICS_ARGS+=(--reference-limit "$REFERENCE_LIMIT")
fi
if [ -n "$WANDB_RUN" ]; then
    METRICS_ARGS+=("--wandb-run" "$WANDB_RUN")
fi
python -m depth.metrics.nest_bench "${METRICS_ARGS[@]}"

echo ""
echo "=============================================="
echo "  throughput computation"
echo "=============================================="

if [ -z "$CFG_MODEL" ]; then
    echo "[WARN] Throughput: skipped because the tokenizer model could not be resolved"
else
    THROUGHPUT_ARGS=(
        "$OUTPUT_PATH"
        "--model" "$CFG_MODEL"
        "--elapsed-sec" "$INFER_ELAPSED"
    )
    if [ -n "$GPU_MEM_PEAK_GB" ]; then
        THROUGHPUT_ARGS+=("--gpu-memory-peak-gb" "$GPU_MEM_PEAK_GB")
    fi
    if [ -n "$WANDB_RUN" ]; then
        THROUGHPUT_ARGS+=("--wandb-run" "$WANDB_RUN")
    fi
    python -m depth.metrics.throughput "${THROUGHPUT_ARGS[@]}" \
        || echo "[WARN] Throughput computation failed, but the eval itself completed"
fi

echo ""
echo "=============================================="
echo "  done"
echo "=============================================="
