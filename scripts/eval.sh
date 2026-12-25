#!/bin/bash
# Run swift infer + eval metrics + throughput. Example: ./scripts/eval.sh <adapter_path> <config_file>

set -euo pipefail

SKIP_DOWNLOAD=false
POSITIONAL_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [options] [adapter] [config_file] [W&B run name]"
            echo ""
            echo "Set ARTIFACT_DIR to a fresh directory for each run (default: eval_results)."
            echo "The adapter is a local path or a Hugging Face Hub repo id."
            echo "If the adapter is omitted, the base model is evaluated."
            echo "If the first argument ends in .yaml, it is treated as the config file."
            echo ""
            echo "Options:"
            echo "  --skip-download         Skip dataset download"
            echo "  -h, --help              Show this help"
            echo ""
            echo "Examples:"
            echo "  $0 /path/to/checkpoint-236"
            echo "  $0 <hf_org>/<adapter_repo>"
            echo "  $0 /path/to/checkpoint-236 configs/eval/qwen3_5_4b.yaml eval-grpo-250225"
            echo "  $0 configs/eval/qwen3_5_4b.yaml eval-base-4b"
            exit 0
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift
            ;;
    esac
done

ADAPTER_PATH=""
CONFIG_FILE="configs/eval/qwen3_5_4b.yaml"
WANDB_RUN=""

if [ ${#POSITIONAL_ARGS[@]} -ge 1 ]; then
    if [[ -z "${POSITIONAL_ARGS[0]//[[:space:]]/}" ]]; then
        echo "Error: empty adapter. Supply an adapter or pass the YAML as the first argument for Base." >&2
        exit 1
    elif [[ "${POSITIONAL_ARGS[0]}" == *.yaml ]]; then
        CONFIG_FILE="${POSITIONAL_ARGS[0]}"
        WANDB_RUN="${POSITIONAL_ARGS[1]:-}"
    else
        ADAPTER_PATH="${POSITIONAL_ARGS[0]}"
        CONFIG_FILE="${POSITIONAL_ARGS[1]:-configs/eval/qwen3_5_4b.yaml}"
        WANDB_RUN="${POSITIONAL_ARGS[2]:-}"
    fi
fi

if [ -n "$ADAPTER_PATH" ] && [ ! -d "$ADAPTER_PATH" ]; then
    if [[ "$ADAPTER_PATH" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+$ ]]; then
        echo "Adapter not found locally; treating as HF Hub repo id: $ADAPTER_PATH"
    else
        echo "Error: adapter path not found: $ADAPTER_PATH"
        exit 1
    fi
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: config file not found: $CONFIG_FILE"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source "$SCRIPT_DIR/setup_env.sh"

# swift appends to an existing result file. Keep all artifacts in this run's directory.
cd "$PROJECT_ROOT"
RUN_DIR="${ARTIFACT_DIR:-eval_results}"
RESULT_PATH="$RUN_DIR/generations.jsonl"
mkdir -p "$RUN_DIR"
for previous in "$RESULT_PATH" "$RUN_DIR/generations.metrics.json" "$RUN_DIR/throughput.json"; do
    if [[ -e "$previous" ]]; then
        log_error "Existing evaluation output: $previous. Set ARTIFACT_DIR to a fresh directory." >&2
        exit 1
    fi
done

if [ "$SKIP_DOWNLOAD" = false ]; then
    log_info "Downloading dataset..."
    download_dataset --files test.jsonl
fi

GPU_MEM_LOG=""
NVSMI_PID=""
EVAL_TMP=$(mktemp -d "${TMPDIR:-/tmp}/depth-eval.XXXXXXXX")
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
    rm -f -- "$EVAL_TMP/eval.yaml" "$EVAL_TMP/system.txt"
    rmdir "$EVAL_TMP"
}
trap cleanup EXIT

TEST_SPLIT=$(python - "$CONFIG_FILE" "$EVAL_TMP" "${MODEL_PATH:-}" <<'PY'
from pathlib import Path
import sys
import yaml
from depth.prompt import write_swift_prompt

config, directory, model = sys.argv[1:]
settings = yaml.safe_load(Path(config).read_text())
if model:
    settings["model"] = model
settings.pop("system", None)
split = settings.get("val_dataset")
if isinstance(split, list) and len(split) == 1:
    split = split[0]
if not isinstance(split, str) or not Path(split).is_file():
    raise SystemExit("Expected one local val_dataset file for evaluation")
write_swift_prompt(Path(split), Path(directory))
(Path(directory) / "eval.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
print(split)
PY
)
CONFIG_FILE="$EVAL_TMP/eval.yaml"
INFER_ARGS=(--config "$CONFIG_FILE" --use_hf true --external_plugins '')
if [ -n "$ADAPTER_PATH" ]; then
    INFER_ARGS+=(--adapters "$ADAPTER_PATH" --merge_lora true)
fi
INFER_ARGS+=(--system "$EVAL_TMP/system.txt")

echo "=============================================="
echo "Starting model evaluation"
echo "=============================================="
if [ -n "$ADAPTER_PATH" ]; then
    echo "Adapter: $ADAPTER_PATH"
else
    echo "Adapter: none (base model evaluation)"
fi
echo "Config file: $CONFIG_FILE"
if [ -n "$WANDB_RUN" ]; then
    echo "W&B run: $WANDB_RUN"
fi
echo "=============================================="
echo ""

# Claim the result path atomically, even if another run started during setup.
if ! (set -C; : > "$RESULT_PATH"); then
    log_error "Cannot start a new evaluation at $RESULT_PATH. Check ARTIFACT_DIR." >&2
    exit 1
fi
log_info "Writing evaluation results to $RUN_DIR"
INFER_START=$(python -c "import time; print(time.time())")

GPU_MEM_LOG=$(mktemp "${TMPDIR:-/tmp}/gpu-mem.XXXXXX")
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
    log_info "Starting GPU memory peak measurement (nvidia-smi polling PID=$NVSMI_PID)"
fi

swift infer "${INFER_ARGS[@]}" --result_path "$RESULT_PATH"

INFER_END=$(python -c "import time; print(time.time())")
INFER_ELAPSED=$(python -c "print($INFER_END - $INFER_START)")
log_info "swift infer elapsed: ${INFER_ELAPSED} sec"

GPU_MEM_PEAK_GB=""
if [ -n "$NVSMI_PID" ]; then
    stop_monitor
    if [ -s "$GPU_MEM_LOG" ]; then
        GPU_MEM_PEAK_GB=$(awk '/^[0-9]+$/ {found=1; if($1>m) m=$1} END {if(found) printf "%.3f", m/1024}' "$GPU_MEM_LOG")
        [[ -z "$GPU_MEM_PEAK_GB" ]] || log_info "GPU memory peak: ${GPU_MEM_PEAK_GB} GB"
    fi
fi

echo ""
echo "=============================================="
echo "Computing metrics"
echo "=============================================="

METRICS_ARGS=("$RESULT_PATH" --ground-truth-key labels --reference "$TEST_SPLIT")

if [ -n "$WANDB_RUN" ]; then
    METRICS_ARGS+=("--wandb-run" "$WANDB_RUN")
fi
python -m depth.metrics.nest_bench "${METRICS_ARGS[@]}"

echo ""
echo "=============================================="
echo "Computing throughput"
echo "=============================================="

TOKENIZER_MODEL=$(python - "$CONFIG_FILE" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}
print(cfg.get('model', ''))
PY
)

if [ -z "$TOKENIZER_MODEL" ]; then
    log_warn "Throughput: skipping because the tokenizer model could not be resolved"
else
    THROUGHPUT_ARGS=(
        "$RESULT_PATH"
        "--model" "$TOKENIZER_MODEL"
        "--elapsed-sec" "$INFER_ELAPSED"
    )
    if [ -n "$GPU_MEM_PEAK_GB" ]; then
        THROUGHPUT_ARGS+=("--gpu-memory-peak-gb" "$GPU_MEM_PEAK_GB")
    fi
    if [ -n "$WANDB_RUN" ]; then
        THROUGHPUT_ARGS+=("--wandb-run" "$WANDB_RUN")
    fi
    python -m depth.metrics.throughput "${THROUGHPUT_ARGS[@]}" \
        || log_warn "An error occurred during throughput computation, but the main evaluation has completed"
fi

echo ""
echo "=============================================="
echo "Evaluation complete"
echo "=============================================="
