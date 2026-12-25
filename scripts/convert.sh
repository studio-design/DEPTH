#!/bin/bash
# Merge a LoRA adapter with the same base revision used for evaluation.

set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: MODEL_PATH=<base_model> $0 <adapter_path> [output_dir]" >&2
    exit 1
fi

# Released adapters contain only PEFT weights and configuration, without Swift args.json.
: "${MODEL_PATH:?Set MODEL_PATH to the base model revision listed on the adapter card}"
OUTPUT_DIR="${2:-/app/merged/$(basename "$1")}"

swift export \
    --model "$MODEL_PATH" \
    --adapters "$1" \
    --merge_lora true \
    --use_hf true \
    --output_dir "$OUTPUT_DIR"
