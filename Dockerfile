# Use NVIDIA CUDA base image with Python 3.12
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/root/.local/bin:$PATH"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    git \
    ca-certificates \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install uv (fast Python package installer)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Set working directory
WORKDIR /app

# Create virtual environment with Python 3.12
RUN uv venv --python 3.12 --seed /app/.venv

# Activate virtual environment
ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

# Install vLLM with GPT-OSS support using uv (CRITICAL: special build for MXFP4)
RUN uv pip install --pre vllm==0.10.1+gptoss \
    --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
    --index-strategy unsafe-best-match

# Install additional dependencies using uv
RUN uv pip install \
    runpod>=1.6.0 \
    transformers>=4.55.0 \
    accelerate \
    huggingface_hub[hf_transfer]

# Copy handler files
COPY src/ /app/src/
COPY handler.py /app/

# Set the handler
ENV RUNPOD_HANDLER_PATH=/app/handler.py

CMD ["python", "-u", "/app/handler.py"]