# syntax=docker/dockerfile:1
# GPU image: CUDA runtime + vLLM. Build on (or for) a GPU host:
#   docker build -t gpu-llm-inference-vllm:latest .
#   docker run --gpus all -p 8000:8000 \
#     -e ENGINE=vllm -e MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
#     gpu-llm-inference-vllm:latest
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app

COPY requirements.txt requirements-gpu.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-gpu.txt

COPY app/ ./app/

# Model weights are NOT baked into the image — vLLM downloads them to
# the HF cache at first start. Mount a volume at /root/.cache/huggingface
# (or set HF_HOME) so restarts don't re-download gigabytes.
ENV HF_HOME=/models/hf-cache \
    ENGINE=vllm

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /models/hf-cache \
    && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 8000

# Model load on a cold GPU node can take minutes — generous start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
