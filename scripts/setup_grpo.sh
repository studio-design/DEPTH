#!/bin/bash
# Run once in the GRPO container before starting the rollout server or trainer.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"

log_info "GRPO environment setup"

log_info "Checking PyTorch version..."
python -c "import torch; v=torch.__version__; c=torch.version.cuda; print(f'  PyTorch: {v}, CUDA: {c}')"

log_info "Installing transformers, qwen_vl_utils, peft, liger-kernel..."
pip install -U "transformers==5.2.*" "qwen_vl_utils>=0.0.14" peft liger-kernel

log_info "Installing flash-linear-attention (build from source)..."
pip install -U "flash-linear-attention>=0.4.2" --no-build-isolation

log_info "Installing causal-conv1d (build from source)..."
pip install -U git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation

log_info "Installing flash-attn (build from source)..."
pip install "flash-attn==2.8.3" --no-build-isolation

log_info "Installing deepspeed..."
pip install deepspeed

# Work around incorrect linear attention gradients on Hopper with Triton >= 3.4 (FLA #640).
log_info "Installing tilelang..."
pip install tilelang

log_info "Checking bundled vLLM version..."
python -c "import vllm; print(f'  vLLM: {vllm.__version__}')"

# Transformers 5.2 expects a set for ignore_keys_at_rope_validation.
log_info "Applying vLLM Qwen3.5 rope compatibility patch..."
python - <<'PY'
import glob
import os
import re
import vllm

configs_dir = os.path.join(os.path.dirname(vllm.__file__), 'transformers_utils', 'configs')
targets = sorted(glob.glob(os.path.join(configs_dir, 'qwen3_5*.py')))
pattern = re.compile(
    r'(?P<indent>^[ \t]*)(?P<head>(?:kwargs\["ignore_keys_at_rope_validation"\])|ignore_keys_at_rope_validation)\s*=\s*\[\s*\n'
    r'(?P<items>.*?)'
    r'(?P=indent)\]',
    flags=re.MULTILINE | re.DOTALL,
)

for path in targets:
    with open(path, encoding='utf-8') as fh:
        text = fh.read()

    def repl(match):
        indent = match.group('indent')
        head = match.group('head')
        items = match.group('items').rstrip()
        return f'{indent}{head} = {{\n{items}\n{indent}}}'

    patched = pattern.sub(repl, text)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(patched)

    print(f'  Checked: {os.path.basename(path)}')
    for line in patched.splitlines():
        if 'ignore_keys_at_rope_validation' in line:
            print(f'    {line.strip()}')
            break
PY

log_success "Setup complete"
echo "Version check:"
python -c "import vllm; print(f'  vLLM: {vllm.__version__}')"
python -c "import transformers; print(f'  transformers: {transformers.__version__}')"
python -c "import torch; print(f'  PyTorch: {torch.__version__} (CUDA {torch.version.cuda})')"
echo
echo "Run GRPO training (server mode: split rollout and training across GPUs):"
echo "  # Terminal 1: start the rollout server (GPU 0-3)"
echo "  CUDA_VISIBLE_DEVICES=0,1,2,3 \\"
echo "    ./scripts/start_grpo_rollout.sh Qwen/Qwen3.5-4B --tensor-parallel-size 4 --max-model-len 40960"
echo "  # Terminal 2: run GRPO from the SFT adapter (GPU 4-7)"
echo "  ADAPTER_PATH=outputs/sft-qwen3_5_4b/vXX/checkpoint-XXX \\"
echo "  CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC_PER_NODE=4 \\"
echo "    ./scripts/train.sh configs/grpo/qwen3_5_4b.yaml"
