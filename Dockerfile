# SFT image. Build: docker build -t depth:latest .

FROM modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda12.8.1-py311-torch2.9.0-vllm0.13.0-modelscope1.33.0-swift3.12.3

WORKDIR /app

RUN pip config set global.index-url https://pypi.org/simple && \
    pip config set global.trusted-host pypi.org

COPY pyproject.toml .
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/

RUN pip install --no-cache-dir -e .

# Qwen3.5 requires a newer ms-swift than the base image provides.
RUN pip install --no-cache-dir --upgrade \
    "ms-swift[rlhf] @ git+https://github.com/modelscope/ms-swift.git@v4.0.3"

# Use flash-linear-attention to avoid the slower PyTorch fallback.
RUN pip install --no-cache-dir --upgrade \
    "transformers>=5.2.0,<5.4.0" \
    "peft>=0.17,<0.19" \
    "qwen_vl_utils>=0.0.14" \
    "mistral-common>=1.10.0" \
    "liger-kernel-nightly" \
    "flash-linear-attention"

# Work around incorrect linear attention gradients on Hopper with Triton >= 3.4 (FLA #640).
RUN pip install --no-cache-dir tilelang

# Flash Attention 2 (required for packing).
RUN pip install --no-cache-dir flash-attn --no-build-isolation

# Run scripts/setup_sft.sh in the container to avoid compiling causal-conv1d on the build host.
ENV CUDA_HOME=/usr/local/cuda

RUN pip install --no-cache-dir \
    "numpy>=1.26,<2.0" \
    "fsspec<=2025.3.0" \
    "pydantic<2.12"

ENV ARTIFACT_DIR=/opt/artifact
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
ENV NCCL_TIMEOUT=1800
ENV USE_HF=1
ENV HF_HOME=/root/.cache/huggingface
ENV QWENVL_BBOX_FORMAT=legacy

RUN mkdir -p /mnt/workspace /app/datasets /app/outputs /opt/artifact

CMD ["sleep", "infinity"]
