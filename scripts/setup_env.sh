#!/bin/bash
# Set up the training environment. Example: ./scripts/setup_env.sh --init

# Don't leak strict mode into a sourcing shell.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

create_directories() {
    log_info "Creating directory structure"

    local dirs=(
        "$PROJECT_ROOT/datasets"
        "$PROJECT_ROOT/outputs"
        "$PROJECT_ROOT/eval_results"
        "$PROJECT_ROOT/.cache"
    )

    for dir in "${dirs[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            log_info "Created: $dir"
        fi
    done
}

setup_env_file() {
    log_info "Preparing .env config file"

    local env_file="$PROJECT_ROOT/.env"
    local env_example="$PROJECT_ROOT/.env.example"

    if [ -f "$env_file" ]; then
        log_success ".env file already exists"
    elif [ -f "$env_example" ]; then
        cp "$env_example" "$env_file"
        log_success "Created .env from .env.example"
        log_warn "Please set the following environment variables:"
        echo "  - WANDB_MODE: defaults to offline for training"
        echo "  - HF_TOKEN: get it from https://huggingface.co/settings/tokens"
        echo "  - HF_DATASET_REPO: HuggingFace dataset repository"
    else
        log_warn ".env.example not found. Please create .env manually."
    fi
}

setup_environment() {
    if [ -f "$PROJECT_ROOT/.env" ]; then
        set -a
        source "$PROJECT_ROOT/.env"
        set +a
    fi

    export WANDB_DIR="${WANDB_DIR:-$PROJECT_ROOT/.cache/wandb}"
    export PATH="$HOME/.local/bin:$PATH"
}

download_dataset() {
    log_info "Downloading dataset"

    python -m depth.data.download \
        --repo "${HF_DATASET_REPO:-StudioDesign/NEST-Bench}" \
        --revision "${HF_DATASET_REVISION:-main}" \
        --output "$PROJECT_ROOT/datasets" \
        --convert "$@"
}

show_setup_summary() {
    log_success "Initial setup complete"
    echo
    echo "Next steps:"
    echo "  1. Sign in with an approved account: hf auth login"
    echo "  2. Load env vars:    source scripts/setup_env.sh"
    echo "  3. Download dataset: ./scripts/setup_env.sh --download"
    echo "  4. Start training:   ./scripts/train.sh configs/sft/qwen3_5_4b.yaml   # SFT"
    echo "                       ./scripts/train.sh configs/grpo/qwen3_5_4b.yaml  # GRPO"
}

main() {
    INIT_FLAG=false
    DOWNLOAD_FLAG=false

    for arg in "$@"; do
        case "$arg" in
            --init)
                INIT_FLAG=true
                ;;
            --download)
                DOWNLOAD_FLAG=true
                ;;
            --help|-h)
                echo "Usage:"
                echo "  ./scripts/setup_env.sh --init              # Initial setup (run once)"
                echo "  ./scripts/setup_env.sh --init --download   # Initial setup + dataset"
                echo "  source scripts/setup_env.sh                # Set environment variables only (every time)"
                echo "  ./scripts/setup_env.sh --download          # Download dataset"
                exit 0
                ;;
        esac
    done

    if [ "$INIT_FLAG" = true ]; then
        log_info "Starting initial setup"

        create_directories
        setup_env_file

        if [ "$DOWNLOAD_FLAG" = true ]; then
            setup_environment
            download_dataset
        fi

        show_setup_summary
        return 0
    fi

    if [ "$DOWNLOAD_FLAG" = true ]; then
        setup_environment
        download_dataset
        return 0
    fi

    setup_environment
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
else
    setup_environment
fi
