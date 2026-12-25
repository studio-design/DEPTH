#!/bin/bash
# Build CUDA extensions on the GPU node to reduce memory use during the image build.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"

log_info "Eval environment CUDA package setup"

log_info "Checking PyTorch version..."
python -c "import torch; v=torch.__version__; c=torch.version.cuda; print(f'  PyTorch: {v}, CUDA: {c}')"

# --no-deps/--force-reinstall: keep base torch, overwrite stale prebuilt binary.
log_info "Installing flash-attn (source build, approx 5-10 min)..."
pip install --no-cache-dir "flash-attn==2.8.3" --no-build-isolation --no-deps --force-reinstall

log_info "Installing the linear attention and convolution packages used for evaluation..."
pip install --no-cache-dir --no-build-isolation \
    "flash-linear-attention==0.5.0" "fla-core==0.5.0" "causal-conv1d==1.7.0" \
    "transformers==5.3.0"
# The evaluation environment used local CUDA builds without the optional kernels package.
pip uninstall -y kernels

log_info "Checking the SGLang engine and evaluation packages..."
python - <<'PY'
from importlib.metadata import version

import sglang.srt.entrypoints.engine

for name in ("ms-swift", "sglang", "transformers", "peft", "xgrammar",
             "flash-attn", "flash-linear-attention", "fla-core", "causal-conv1d"):
    print(f"  {name}: {version(name)}")
PY
log_success "Setup complete"
