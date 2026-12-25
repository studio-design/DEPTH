#!/bin/bash
# ms-swift training (SFT / RLHF, mode auto-detected from config path).
# Example: ./scripts/train.sh configs/sft/qwen3_5_4b.yaml

set -euo pipefail

SKIP_DOWNLOAD=false
HUB_MODEL_ID="${HF_HUB_MODEL_ID:-}"
CONFIG_FILE=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --hub-model-id)
            HUB_MODEL_ID="$2"
            shift 2
            ;;
        --hub-model-id=*)
            HUB_MODEL_ID="${1#*=}"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [options] <config file> [extra swift args...]"
            echo ""
            echo "Options:"
            echo "  --skip-download          Skip dataset download"
            echo "  --hub-model-id ID        HF Hub upload target (can also be set via env var HF_HUB_MODEL_ID)"
            echo "  -h, --help               Show this help"
            echo ""
            echo "Examples:"
            echo "  $0 configs/sft/qwen3_5_4b.yaml"
            echo "  ADAPTER_PATH=/path/to/sft CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC_PER_NODE=4 $0 configs/grpo/qwen3_5_4b.yaml"
            echo "  $0 --skip-download configs/sft/qwen3_5_4b.yaml"
            echo "  $0 --hub-model-id <your-org>/depth-sft-4b configs/sft/qwen3_5_4b.yaml"
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            if [ -z "$CONFIG_FILE" ]; then
                CONFIG_FILE="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [ -z "$CONFIG_FILE" ]; then
    echo "Error: no config file specified"
    echo "Usage: $0 [options] <config file> [extra swift args...]"
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: config file not found: $CONFIG_FILE"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source "$SCRIPT_DIR/setup_env.sh"

if [[ "$CONFIG_FILE" =~ (^|/)sft/ ]]; then
    TRAIN_MODE="sft"
    SWIFT_CMD="swift sft"
else
    TRAIN_MODE="rlhf"
    SWIFT_CMD="swift rlhf"
fi

# Resolve options used by both the wrapper and Swift exactly once.
DATASET_OVERRIDE=""
OUTPUT_OVERRIDE=""
FORWARDED=()
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
    arg="${EXTRA_ARGS[$i]}"
    key="${arg%%=*}"
    case "$key" in
        --dataset|--output_dir|--output-dir|--model)
            if [[ "$arg" == *=* ]]; then
                value="${arg#*=}"
            else
                i=$((i+1))
                value="${EXTRA_ARGS[$i]:-}"
            fi
            if [[ -z "${value//[[:space:]]/}" || "$value" == --* ]]; then
                echo "Missing value for $key" >&2
                exit 1
            fi
            case "$key" in
                --dataset)
                    if [[ -n "$DATASET_OVERRIDE" ]]; then
                        echo "Expected one training split" >&2
                        exit 1
                    fi
                    DATASET_OVERRIDE="$value"
                    ;;
                --model) MODEL_PATH="$value" ;;
                *) OUTPUT_OVERRIDE="$value" ;;
            esac
            ;;
        --system)
            echo "Use the masked system prompt supplied with the split." >&2
            exit 1
            ;;
        --config)
            echo "Supply one configuration as the first positional argument" >&2
            exit 1
            ;;
        *) FORWARDED+=("$arg") ;;
    esac
done
EXTRA_ARGS=("${FORWARDED[@]}")

if [[ -n "$DATASET_OVERRIDE" ]]; then
    if [[ ! -s "$DATASET_OVERRIDE" || ! -f "$DATASET_OVERRIDE" ]]; then
        echo "Expected a nonempty local dataset: $DATASET_OVERRIDE" >&2
        exit 1
    fi
elif [[ "$SKIP_DOWNLOAD" == false ]]; then
    download_dataset --files train.jsonl
fi

if [[ "$TRAIN_MODE" == "rlhf" && -z "${ADAPTER_PATH:-}" ]]; then
    log_warn "No ADAPTER_PATH set. The default GRPO config starts from Base without an SFT adapter."
fi

# ADAPTER_PATH injects an SFT LoRA adapter without merging (ms-swift issue #5608).
# RLHF also needs --ref_adapters so the reference policy loads the same adapter.
if [ -n "${ADAPTER_PATH:-}" ]; then
    log_info "Using SFT adapter: $ADAPTER_PATH"

    EXTRA_ARGS=("--adapters" "$ADAPTER_PATH" "${EXTRA_ARGS[@]}")
    if [ "$TRAIN_MODE" = "rlhf" ]; then
        EXTRA_ARGS=("--ref_adapters" "$ADAPTER_PATH" "${EXTRA_ARGS[@]}")
        log_info "RLHF mode: passing SFT adapter to both --adapters and --ref_adapters"
    else
        log_info "SFT mode: passing adapter to --adapters (equivalent to resume)"
    fi
fi

# nvidia-smi lists the whole host even when CUDA has a visibility mask.
if [[ -n "${NPROC_PER_NODE:-}" && ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive NPROC_PER_NODE" >&2
    exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    GPU_ID='([0-9]+|GPU-[a-zA-Z0-9-]+|MIG-[a-zA-Z0-9/-]+)'
    if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^$GPU_ID(,$GPU_ID)*$ ]]; then
        echo "Expected a nonempty list of GPU IDs in CUDA_VISIBLE_DEVICES" >&2
        exit 1
    fi
    IFS=, read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
    declare -A selected_gpus=()
    for device in "${GPU_IDS[@]}"; do selected_gpus["$device"]=1; done
    if (( ${#selected_gpus[@]} != ${#GPU_IDS[@]} )); then
        echo "Duplicate GPU in CUDA_VISIBLE_DEVICES" >&2
        exit 1
    fi
    if (( ${NPROC_PER_NODE:-0} > ${#GPU_IDS[@]} )); then
        echo "NPROC_PER_NODE exceeds the visible GPU count" >&2
        exit 1
    fi
    export NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_IDS[@]}}"
elif [[ -n "${NPROC_PER_NODE:-}" ]]; then
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NPROC_PER_NODE - 1)))
    export CUDA_VISIBLE_DEVICES
elif command -v nvidia-smi &>/dev/null; then
    NUM_GPUS=$(nvidia-smi --list-gpus | awk '/^GPU / {n++} END {print n+0}')
    if (( NUM_GPUS > 1 )); then
        export NPROC_PER_NODE="$NUM_GPUS"
    fi
fi
if (( ${NPROC_PER_NODE:-0} > 1 )); then
    export MASTER_ADDR="${MASTER_ADDR:-localhost}"
    export MASTER_PORT="${MASTER_PORT:-29500}"
fi

# Swift can log the full prompt in the run configuration.
export WANDB_MODE="${WANDB_MODE:-offline}"

# Swift 4.0.3 appends YAML after the command line. Drop overridden defaults
# and leave parsing of lists, booleans and numeric types to Swift itself.
TRAIN_TMP=$(mktemp -d "${TMPDIR:-/tmp}/depth-train.XXXXXXXX")
trap 'rm -f -- "$TRAIN_TMP/train.jsonl" "$TRAIN_TMP/train.yaml" "$TRAIN_TMP/system.txt"; rmdir "$TRAIN_TMP"' EXIT
python - "$CONFIG_FILE" "$TRAIN_TMP" "$PROJECT_ROOT" "$TRAIN_MODE" \
    "$DATASET_OVERRIDE" "$OUTPUT_OVERRIDE" "${MODEL_PATH:-}" \
    "${EXTRA_ARGS[@]}" <<'PY'
import sys
from pathlib import Path
import yaml
from depth.data.download import prepare_training_split
from depth.prompt import write_swift_prompt

config, directory, root, mode, dataset, output, model, *args = sys.argv[1:]
temporary = Path(directory)
defaults = yaml.safe_load(Path(config).read_text())
settings = {key.replace("-", "_"): value for key, value in defaults.items()}
for arg in args:
    if arg.startswith("--"):
        key = arg[2:].partition("=")[0].replace("-", "_")
        settings.pop(key, None)
        if key.startswith("no_") and isinstance(settings.get(key[3:]), bool):
            del settings[key[3:]]
if model:
    settings["model"] = model
if output:
    settings["output_dir"] = output
source = str(Path(dataset).resolve()) if dataset else settings.get("dataset")
if isinstance(source, list) and len(source) == 1:
    source = source[0]
if not isinstance(source, str) or not source.strip():
    raise SystemExit("Expected one local training split")
split = Path(root) / source
# Read the prompt beside the original split, before any temporary conversion.
write_swift_prompt(split, temporary)
settings.pop("system", None)
settings["dataset"] = str(prepare_training_split(
    split, temporary / "train.jsonl", include_solution=mode == "rlhf"
))
(temporary / "train.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
PY
CONFIG_FILE="$TRAIN_TMP/train.yaml"

echo "=============================================="
echo "Starting ms-swift ${TRAIN_MODE^^} training"
echo "=============================================="
echo "Mode: $TRAIN_MODE"
echo "Config file: $CONFIG_FILE"
echo "Working directory: $PROJECT_ROOT"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "GPU: $CUDA_VISIBLE_DEVICES"
fi
if [ -n "${NPROC_PER_NODE:-}" ]; then
    echo "Processes per node: $NPROC_PER_NODE"
fi
echo "=============================================="
echo ""

cd "$PROJECT_ROOT"
if [[ -n "$HUB_MODEL_ID" ]]; then
    BASE_MODEL=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["model"])' "$CONFIG_FILE")
    if [[ -d "$BASE_MODEL" ]]; then
        BASE_MODEL="${HF_MODEL_REPO:?Set HF_MODEL_REPO to the original Hub ID for the local base model}"
    fi
fi

# Only export a new run from the configured output directory.
if [[ -n "$HUB_MODEL_ID" || -n "${ARTIFACT_DIR:-}" ]]; then
    TRAIN_OUTPUT_DIR=$(python - "$CONFIG_FILE" <<'PY'
from pathlib import Path
import sys
import yaml

root = yaml.safe_load(Path(sys.argv[1]).read_text()).get("output_dir")
if not isinstance(root, str) or not root.strip():
    raise SystemExit("Expected output_dir in the training configuration")
print(Path(root).resolve())
PY
)
    PREVIOUS_RUNS=("$TRAIN_OUTPUT_DIR"/v*)
fi

$SWIFT_CMD \
    --config "$CONFIG_FILE" \
    --system "$TRAIN_TMP/system.txt" \
    "${EXTRA_ARGS[@]}"

if [[ -z "$HUB_MODEL_ID" && -z "${ARTIFACT_DIR:-}" ]]; then
    exit 0
fi

RUN_DIR=$(python - "$TRAIN_OUTPUT_DIR" "${PREVIOUS_RUNS[@]}" <<'PY'
from pathlib import Path
import sys
from depth.data.upload import select_run

try:
    print(select_run(Path(sys.argv[1]), set(map(Path, sys.argv[2:]))))
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc
PY
)
log_info "Training run: $RUN_DIR"

if [[ -n "${ARTIFACT_DIR:-}" ]]; then
    DESTINATION="$ARTIFACT_DIR/$(basename "$TRAIN_OUTPUT_DIR")/$(basename "$RUN_DIR")"
    log_info "Copying artifacts: $RUN_DIR -> $DESTINATION"
    mkdir -p "$(dirname "$DESTINATION")"
    if ! mkdir "$DESTINATION" || ! cp -R "$RUN_DIR/." "$DESTINATION/"; then
        log_error "Artifact copy failed: $DESTINATION" >&2
        exit 1
    fi
    log_success "Artifact copy complete"
fi

if [[ -n "$HUB_MODEL_ID" ]]; then
    log_info "Uploading to HuggingFace Hub..."
    python -m depth.data.upload \
        --run-dir "$RUN_DIR" \
        --hub-model-id "$HUB_MODEL_ID" \
        --base-model "$BASE_MODEL"
fi
