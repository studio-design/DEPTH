#!/bin/bash
# Pre-fetch a base model from the Hugging Face Hub.
# e.g. HF_MODEL_REPO=Qwen/Qwen3.5-4B ./scripts/download_model.sh

set -euo pipefail

_log_info()    { echo -e "[INFO] $1" >&2; }
_log_success() { echo -e "[OK] $1" >&2; }
_log_error()   { echo -e "[ERROR] $1" >&2; }

HF_MODEL_REPO="${HF_MODEL_REPO:-}"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-/app/models}"

while [ $# -gt 0 ]; do
    case "$1" in
        --output)
            MODEL_LOCAL_DIR="$2"
            shift 2
            ;;
        --output=*)
            MODEL_LOCAL_DIR="${1#*=}"
            shift
            ;;
        --help|-h)
            echo "Usage: HF_MODEL_REPO=<repo> $0 [options]"
            echo ""
            echo "Options:"
            echo "  --output DIR    Download destination directory (default: /app/models)"
            echo "  -h, --help      Show this help"
            echo ""
            echo "Required environment variables:"
            echo "  HF_MODEL_REPO   HF Hub repo id of the model (e.g. Qwen/Qwen3.5-4B)"
            exit 0
            ;;
        *)
            shift
            ;;
    esac
done

_hf_download() {
    local repo="$1" dest="$2"
    if command -v hf >/dev/null 2>&1; then
        hf download "$repo" --local-dir "$dest" >&2
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$repo" --local-dir "$dest" >&2
    else
        python -c \
            "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])" \
            "$repo" "$dest" >&2
    fi
}

validate_env() {
    if [ -z "$HF_MODEL_REPO" ]; then
        _log_error "Environment variable HF_MODEL_REPO is not set"
        return 1
    fi
}

download_model() {
    local model_name
    model_name="$(basename "$HF_MODEL_REPO")"
    local local_path="${MODEL_LOCAL_DIR}/${model_name}"

    _log_info "=== Downloading model from Hugging Face Hub ==="
    _log_info "Source: ${HF_MODEL_REPO}"
    _log_info "Dest:   ${local_path}"

    mkdir -p "$local_path"

    # stdout is reserved for the return value
    _hf_download "$HF_MODEL_REPO" "$local_path"

    _log_success "Model download complete: ${local_path}"

    echo "$local_path"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    validate_env
    download_model
fi
