#!/bin/bash
# Run once in the SFT container before training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_env.sh"

log_info "SFT environment setup"

log_info "Checking PyTorch version..."
python -c "import torch; v=torch.__version__; c=torch.version.cuda; print(f'  PyTorch: {v}, CUDA: {c}')"

log_info "Checking nvcc / CUDA_HOME..."
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if ! command -v nvcc >/dev/null 2>&1; then
    log_error "nvcc not found. Please check CUDA_HOME=${CUDA_HOME}."
    exit 1
fi
nvcc --version | tail -2 | sed 's/^/  /'
echo "  CUDA_HOME=${CUDA_HOME}"

# Liger 0.7.0 lacks the Qwen3.5 patch.
log_info "Checking liger-kernel Qwen3.5 support..."
python - <<'PY'
import sys
try:
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN
except ImportError as e:
    print(f"  ERROR: failed to import liger-kernel: {e}")
    sys.exit(1)

if "qwen3_5" not in MODEL_TYPE_TO_APPLY_LIGER_FN:
    print("  ERROR: liger-kernel does not support Qwen3.5.")
    print("  Please install liger-kernel-nightly:")
    print("    pip install -U liger-kernel-nightly")
    sys.exit(1)

print("  liger-kernel: qwen3_5 supported")
PY

log_info "Checking flash-linear-attention import..."
python - <<'PY'
import sys
try:
    import fla  # noqa: F401
    print("  flash-linear-attention: OK")
except ImportError as e:
    print(f"  ERROR: failed to import fla: {e}")
    print("  Please check that flash-linear-attention is installed in the Dockerfile.")
    sys.exit(1)
PY

# Build against the installed PyTorch to match CUDA 12.8.
log_info "Checking causal-conv1d status..."
if python -c "import causal_conv1d; from causal_conv1d import causal_conv1d_fn" 2>/dev/null; then
    log_success "causal-conv1d is already installed"
else
    log_info "Installing causal-conv1d (source build, takes 5-10 minutes)..."
    pip install -U setuptools wheel ninja packaging
    pip install -U --no-cache-dir --no-build-isolation causal-conv1d
fi

log_info "Checking causal-conv1d import..."
python - <<'PY'
import sys
try:
    import causal_conv1d
    from causal_conv1d import causal_conv1d_fn  # noqa: F401
    print(f"  causal_conv1d: {causal_conv1d.__file__}")
except ImportError as e:
    print(f"  ERROR: failed to import causal_conv1d: {e}")
    sys.exit(1)
PY

log_success "Setup complete"
echo "Version check:"
python -c "import torch; print(f'  PyTorch: {torch.__version__} (CUDA {torch.version.cuda})')"
python -c "import transformers; print(f'  transformers: {transformers.__version__}')"
python -c "import importlib.metadata as m; print(f'  liger-kernel-nightly: {m.version(\"liger-kernel-nightly\")}')" 2>/dev/null || true
python -c "import importlib.metadata as m; print(f'  flash-linear-attention: {m.version(\"flash-linear-attention\")}')" 2>/dev/null || true
python -c "import importlib.metadata as m; print(f'  causal-conv1d: {m.version(\"causal-conv1d\")}')" 2>/dev/null || true
echo
echo "Run SFT training: ./scripts/train.sh configs/sft/qwen3_5_4b.yaml"
