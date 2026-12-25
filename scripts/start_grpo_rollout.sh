#!/bin/bash
# Launch the GRPO rollout server (swift rollout) for a model ID or local path.
# Example: ./scripts/start_grpo_rollout.sh Qwen/Qwen3.5-4B

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

source "$SCRIPT_DIR/setup_env.sh"

HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-2}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
MODEL_ARG="${VLLM_MODEL:-}"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --host)
            HOST="$2"
            shift 2
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --tensor-parallel-size)
            TENSOR_PARALLEL_SIZE="$2"
            shift 2
            ;;
        --tensor-parallel-size=*)
            TENSOR_PARALLEL_SIZE="${1#*=}"
            shift
            ;;
        --max-model-len)
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --max-model-len=*)
            MAX_MODEL_LEN="${1#*=}"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [model ID or local path] [extra rollout args]"
            echo ""
            echo "Options:"
            echo "  --host HOST                  Listen host (default: ${HOST})"
            echo "  --port PORT                  Port (default: ${PORT})"
            echo "  --tensor-parallel-size N     TP size (default: ${TENSOR_PARALLEL_SIZE})"
            echo "  --max-model-len N            Max context length (default: ${MAX_MODEL_LEN})"
            echo "  -h, --help                   Show this help"
            echo ""
            echo "Specify the model via argument or VLLM_MODEL (HF Hub repo / local path). Extra args are passed through to swift rollout."
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -*)
            EXTRA_ARGS+=("$1")
            if [ $# -gt 1 ]; then
                case "$2" in
                    -*)
                        ;;
                    *)
                        EXTRA_ARGS+=("$2")
                        shift
                        ;;
                esac
            fi
            shift
            ;;
        *)
            if [ -z "$MODEL_ARG" ]; then
                MODEL_ARG="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

MODEL_PATH=""
if [ -n "$MODEL_ARG" ]; then
    MODEL_PATH="$MODEL_ARG"
else
    echo "Error: no model specified." >&2
    echo "Pass a model ID (HF Hub repo) / local path as an argument or via VLLM_MODEL." >&2
    exit 1
fi

echo "=============================================="
echo "Starting GRPO rollout server"
echo "=============================================="
echo "Model: $MODEL_PATH"
echo "Host: $HOST"
echo "Port: $PORT"
echo "TP size: $TENSOR_PARALLEL_SIZE"
echo "max_model_len: $MAX_MODEL_LEN"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "GPU: $CUDA_VISIBLE_DEVICES"
fi
echo "=============================================="
echo ""

cd "$PROJECT_ROOT"
exec swift rollout \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --vllm_tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
    --vllm_max_model_len "$MAX_MODEL_LEN" \
    "${EXTRA_ARGS[@]}"
