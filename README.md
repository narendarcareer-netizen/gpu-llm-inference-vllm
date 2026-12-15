# GPU LLM Inference with vLLM — OpenAI-Compatible Gateway

An OpenAI-compatible inference gateway that serves a large language
model with **vLLM** on GPU — continuous batching, PagedAttention, and
prefix caching — behind the operational surface a platform team needs:
health/readiness probes, Prometheus metrics (TTFT, latency, token
throughput, in-flight requests), and Kubernetes manifests with GPU
resource requests.

Project 3 of a 5-project AI Infrastructure portfolio. Project 1
containerized a CPU model, Project 2 provisioned the AWS/EKS platform
with Terraform (including the GPU node group this service schedules
onto), and this project serves the LLM on that GPU capacity.

```
  client (OpenAI SDK / curl)
        │  POST /v1/chat/completions  (streaming SSE or JSON)
        ▼
  ┌───────────────────────────────┐
  │  FastAPI gateway (:8000)      │  validation, concurrency cap,
  │  /health /ready /metrics      │  request ids, timeouts
  └──────────────┬────────────────┘
                 │  AsyncLLMEngine.generate()
  ┌──────────────▼────────────────┐
  │  vLLM on NVIDIA GPU           │  PagedAttention KV cache,
  │  Llama-3.1-8B-Instruct        │  continuous batching,
  │                               │  prefix caching
  └───────────────────────────────┘
```

## Two engines, one interface

| Engine | When | Behaviour |
|---|---|---|
| `vllm` | GPU host with `requirements-gpu.txt` installed | Real inference via vLLM's `AsyncLLMEngine` |
| `mock` | Anywhere else (laptop, CI, this repo's tests) | Deterministic CPU stand-in with the same API shape — same endpoints, streaming, usage accounting, and metrics |

`ENGINE=auto` (default) picks vLLM when CUDA + the `vllm` package are
present and falls back to the mock otherwise. `ENGINE=vllm` **fails
fast** when no GPU is available — production must never silently
serve mock output. Every metric carries the engine identity
(`llm_engine_ready{engine="mock"|"vllm"}`), and `/engine/info` reports
which engine is serving, so mock numbers are never mistaken for GPU
benchmarks.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat; `stream: true` for SSE token streaming |
| `POST /v1/completions` | OpenAI-compatible text completion |
| `GET /v1/models` | Served model list |
| `GET /v1/models/{model_id}` | Retrieve one served model (404 for anything else) |
| `GET /health` | Liveness — process is up |
| `GET /ready` | Readiness — engine loaded (on GPU: weights loaded, CUDA graphs built) |
| `GET /version` | Service + engine + model identity and uptime (rollout checks) |
| `GET /engine/info` | Engine, model, device, uptime, concurrency cap |
| `GET /metrics` | Prometheus: requests, TTFT, latency, tokens, in-flight gauge, semaphore queue wait, request errors |

```bash
curl -s -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain PagedAttention briefly"}],"max_tokens":128}'

# streaming (Server-Sent Events)
curl -s -N -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to ten"}],"max_tokens":64,"stream":true}'
```

Any OpenAI SDK works against it by pointing `base_url` at the gateway.

## Configuration

All via environment variables (see `app/config.py`, `k8s/configmap.yaml`):

| Variable | Default | Meaning |
|---|---|---|
| `ENGINE` | `auto` | `auto` \| `vllm` \| `mock` |
| `MODEL_NAME` | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face model id |
| `SERVED_MODEL_NAME` | `llama-3.1-8b-instruct` | Name clients use |
| `GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU memory vLLM may use (weights + KV cache) |
| `MAX_MODEL_LEN` | `8192` | Max context length (prompt + generation) |
| `TENSOR_PARALLEL_SIZE` | `1` | GPUs per replica (tensor parallelism) |
| `MAX_NUM_SEQS` | `256` | Max concurrent sequences in a batch |
| `ENABLE_PREFIX_CACHING` | `true` | Reuse KV cache for shared prompt prefixes |
| `DTYPE` | `auto` | `auto` \| `float16` \| `bfloat16` \| `float32` \| `half` (case-insensitive) |
| `QUANTIZATION` | — | `awq` \| `gptq` \| `fp8` (case-insensitive; must match the checkpoint) |
| `MAX_CONCURRENT_REQUESTS` | `64` | Gateway-level concurrency cap (semaphore) |
| `REQUEST_TIMEOUT_SECONDS` | `120` | Per-request generation timeout (JSON: 504; streaming: SSE error event before `[DONE]`) |

## Run it locally (CPU mock — no GPU needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ENGINE=mock uvicorn app.main:app --host 0.0.0.0 --port 8000
./scripts/smoke_test.sh
python scripts/benchmark.py --requests 20 --concurrency 4
```

## Run it on a GPU host

```bash
# Docker (recommended)
docker build -t gpu-llm-inference-vllm:latest .
docker run --gpus all -p 8000:8000 \
  -e ENGINE=vllm -e MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
  -v hf-cache:/models/hf-cache \
  gpu-llm-inference-vllm:latest

# …or docker compose
docker compose --profile gpu up --build

# …or bare metal
pip install -r requirements.txt -r requirements-gpu.txt
ENGINE=vllm uvicorn app.main:app --host 0.0.0.0 --port 8000
```

First start downloads the model weights (several GB) into the HF
cache; mount a volume there so restarts are fast. Llama checkpoints
are gated on Hugging Face — accept the license and set `HF_TOKEN` if
the download is rejected.

## Deploy to Kubernetes (GPU nodes)

Prerequisites: NVIDIA device plugin installed, GPU nodes labelled
`accelerator=nvidia-gpu` (the EKS GPU node group from Project 2).

```bash
docker build -t gpu-llm-inference-vllm:latest .
# push to your registry and update the image in k8s/deployment.yaml
kubectl apply -f k8s/
kubectl get pods -l app=llm-gateway -w   # model load takes minutes
kubectl port-forward svc/llm-gateway 8000:80
./scripts/smoke_test.sh
```

The Deployment requests `nvidia.com/gpu: 1`, uses a startup probe so
slow model loads aren't killed by liveness checks, and caches weights
on node-local storage. The HPA scales on `llm_requests_in_flight`
(via prometheus-adapter) rather than GPU utilisation — under
continuous batching the GPU reads ~100% even with an empty queue, so
queue depth is the honest scaling signal.

## Benchmarks

```bash
python scripts/benchmark.py --url http://localhost:8000 \
    --requests 50 --concurrency 8 --max-tokens 256
```

Reports TTFT (p50/p95), end-to-end latency, and aggregate tokens/sec,
and prints the serving engine first so results are attributable.

**Mock-engine numbers (this repo's dev environment, CPU):** 8 requests
at concurrency 4, 32 tokens each — TTFT p50 15 ms, latency p50 341 ms,
~370 tokens/s aggregate. These reflect the mock's simulated 10 ms/token
delay; they verify the harness, not GPU performance. Run the same
command against a GPU deployment for real vLLM numbers.

## Tests

```bash
pytest -q
# 44 passed
```

The suite runs against the mock engine and covers chat + text
completions, SSE streaming shape (including the terminal chunk for
empty, stop-truncated completions and the streaming request
timeout), determinism, validation (bad roles,
oversized `max_tokens`, unknown models, sampling-param bounds), stop
sequences, metrics (including streaming token counters, route-template
request labels with unmatched-path collapse, the HTTP duration
histogram, the semaphore queue-wait histogram, and unknown-model 404s
counted as request errors), model retrieve, request-id propagation, the `/version`
endpoint, and `Settings.from_env` parsing/validation — including
case-insensitive `DTYPE`/`QUANTIZATION` and empty-model rejection
(`tests/test_config.py`).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Pod `Pending` forever | No GPU capacity / node label mismatch — check `kubectl describe pod` events and the `accelerator` label |
| `ENGINE=vllm but vLLM/CUDA not available` | Running the CPU image or no GPU visible — use the CUDA `Dockerfile` and `--gpus all` / device plugin |
| CUDA out of memory at startup | Lower `GPU_MEMORY_UTILIZATION` (e.g. 0.85) or `MAX_MODEL_LEN`; check nothing else holds the GPU (`nvidia-smi`) |
| `/ready` 503 for minutes | Normal on cold start — weights download + CUDA graph capture; watch logs, the startup probe allows ~10 min |
| HF download 401/403 | Gated model — accept the license on Hugging Face and pass `HF_TOKEN` |
| High TTFT under load | Queueing: raise `MAX_NUM_SEQS`, scale replicas, or shorten prompts; check `llm_requests_in_flight` and `llm_queue_wait_seconds` to tell queueing apart from slow generation |
| Stream ends with a `generation timed out` error event | Generation exceeded `REQUEST_TIMEOUT_SECONDS` mid-stream — raise the timeout, shorten `max_tokens`, or check `llm_queue_wait_seconds` for slot starvation |

## Verified on this build

- `pytest`: 44/44 pass against the mock engine (chat, completions,
  streaming — including empty-completion terminal chunk and the
  streaming timeout — validation, metrics, request ids, `/version`,
  config parsing/validation).
- Live smoke test: server booted, `/health` + `/ready` OK,
  non-streaming and SSE-streaming chat completions returned
  OpenAI-shaped payloads, `/metrics` exposed all `llm_*` series;
  the empty-completion stream returned its terminal chunk live, and
  the smoke script passed 3/3 consecutive runs after a SIGPIPE
  (`head` + `pipefail`) flake in it was fixed.
- Benchmark harness run end-to-end (mock numbers above).
- K8s manifests + compose + CI workflow: YAML-validated.
- **Not run here:** `docker build`, `kubectl apply`, and real vLLM
  inference — this environment has no Docker, no cluster, and no GPU.
  The GPU path (`Dockerfile`, `requirements-gpu.txt`, `VLLMEngine`)
  follows vLLM's documented `AsyncLLMEngine` API but has not been
  executed against a real GPU yet; use the commands above on a GPU
  host and treat the first run as the verification.

## What's next (Project 4)

`ai-infrastructure-monitoring` — Prometheus/Grafana dashboards and
alerts over exactly the signals this service emits (TTFT, token
throughput, in-flight requests, GPU utilisation).
