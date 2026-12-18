# gpu-llm-inference-vllm

A small FastAPI gateway that puts an OpenAI-compatible API in front of
vLLM. Point an OpenAI client at it, ask for chat completions, get tokens
back — either as one JSON response or streamed over SSE. Behind that
there's the stuff you need once something is actually running in
production: health and readiness probes, Prometheus metrics, a
concurrency cap, per-request timeouts, and Kubernetes manifests that ask
for a GPU.

I built this as project 3 in a five-project AI infrastructure portfolio
I'm working through. Project 1 containerized a CPU model, project 2 set
up the AWS/EKS platform with Terraform (including the GPU node group),
and this one is the serving layer that would run on those nodes.

One thing to say up front, because it shapes everything else in this
repo: I developed and tested this without a real GPU. The vLLM path is
written against vLLM's documented `AsyncLLMEngine` API, but it has not
been run or benchmarked on actual hardware. What the tests exercise —
and what you'll get if you clone this and run it on a laptop — is a
deterministic CPU mock engine that speaks the same API. The mock exists
so the gateway behaviour (streaming, metrics, timeouts, validation) can
be built and tested anywhere. It is not a language model and doesn't
pretend to be one. Every metric carries an `engine` label, and
`/engine/info` tells you which engine answered, so there's no way to
mistake mock numbers for GPU numbers. The first run on a real GPU host
is still the real verification of that path.

## Why vLLM

Mostly three things. Continuous batching: instead of waiting for a whole
batch to finish before admitting new requests, vLLM slots new sequences
in as old ones complete, which keeps the GPU busy under mixed-length
workloads. PagedAttention: the KV cache is managed in blocks like
virtual memory pages, so memory isn't wasted on pre-allocated space for
sequences that may never grow that long. And prefix caching, which
reuses KV blocks when requests share a prompt prefix — useful when
every request starts with the same system prompt.

The gateway wraps vLLM rather than exposing it directly because I
wanted control over the HTTP surface: request IDs, a semaphore cap on
in-flight generations, timeouts that behave sensibly mid-stream, and
metrics labelled the way I want them. vLLM ships its own OpenAI server,
and for a lot of setups that's the right choice. This repo is me
learning what sits around the engine.

## Running it without a GPU

This is the path the tests use, and it's the quickest way to poke at
the API:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ENGINE=mock uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then, in another terminal:

```bash
./scripts/smoke_test.sh
python scripts/benchmark.py --requests 20 --concurrency 4
```

Or with Docker, using the CPU image:

```bash
docker build -f Dockerfile.cpu -t gpu-llm-inference-vllm:cpu .
docker run --rm -p 8000:8000 gpu-llm-inference-vllm:cpu
# or: docker compose up --build
```

The mock generates words from a fixed 29-word vocabulary, seeded by a
hash of the prompt, so the same prompt always produces the same
completion. Output reads like word salad ("batching high on..."), which
is fine — determinism is what I want from it, not coherence. It sleeps
10 ms per token by default (`MOCK_TOKEN_DELAY_SECONDS`) so streaming and
time-to-first-token behave visibly instead of finishing instantly.

## Running it on a GPU

You need an NVIDIA GPU, CUDA 12.x, and `requirements-gpu.txt` installed
on top of the base requirements. Docker is the path I'd take:

```bash
docker build -t gpu-llm-inference-vllm:latest .
docker run --gpus all -p 8000:8000 \
  -e ENGINE=vllm -e MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
  -v hf-cache:/models/hf-cache \
  gpu-llm-inference-vllm:latest
```

`docker compose --profile gpu up --build` does the same thing. Bare
metal works too:

```bash
pip install -r requirements.txt -r requirements-gpu.txt
ENGINE=vllm uvicorn app.main:app --host 0.0.0.0 --port 8000
```

First start downloads the model weights — several GB for the default
Llama-3.1-8B-Instruct — into the Hugging Face cache. Mount a volume
there (`HF_HOME` is set to `/models/hf-cache` in the image) or every
restart pays that download again. Llama checkpoints are gated on
Hugging Face, so accept the license and set `HF_TOKEN` if the download
comes back 401/403.

Engine selection is worth understanding before you deploy anything.
`ENGINE=auto` (the default) uses vLLM when the package imports and CUDA
is visible, and falls back to the mock otherwise — convenient on a
laptop, dangerous in production. `ENGINE=vllm` fails fast at startup if
vLLM or CUDA isn't available. Use that anywhere real. Silently serving
mock output because a driver didn't load is the kind of failure you
find out about from a user.

## The API

| Endpoint | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat completion; `"stream": true` for SSE |
| `POST /v1/completions` | Plain text completion |
| `GET /v1/models` | List served models (there's one) |
| `GET /v1/models/{model_id}` | Retrieve a model; 404 for anything not served |
| `GET /health` | Liveness. Process is up, nothing more |
| `GET /ready` | Readiness. 503 until the engine has loaded |
| `GET /version` | Service version, engine, model, uptime |
| `GET /engine/info` | Engine details: device, load time, concurrency cap |
| `GET /metrics` | Prometheus metrics |

```bash
curl -s -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain PagedAttention briefly"}],"max_tokens":128}'

# streaming
curl -s -N -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to ten"}],"max_tokens":64,"stream":true}'
```

Any OpenAI SDK works if you point its `base_url` at the gateway. Ask
for a model that isn't served and you get a 404 naming the one that is.
Retrieving by the full Hugging Face id works too, slash and all
(`GET /v1/models/meta-llama/Llama-3.1-8B-Instruct`) — that needed a
`:path` converter on the route, because a plain path segment can't
match an id with a slash in it, and the first version 404'd it.
Sampling parameters are bounded (`temperature` 0–2, `top_p` in (0, 1],
`max_tokens` up to 4096) and out-of-range values come back as 422s
rather than being silently clamped. Blank input is a 422 as well: a
whitespace-only prompt or chat message would otherwise burn a
generation slot producing noise from nothing. Stop sequences follow
the OpenAI rules — at most four, none of them empty (an empty stop
matches at position 0 and would truncate every completion to
nothing; a `"\n"` stop is fine).

One behaviour difference between the two paths, because it surprised me
while writing it: a non-streaming request that exceeds
`REQUEST_TIMEOUT_SECONDS` gets a 504. A streaming request can't — the
headers are already sent — so it gets an SSE error event
(`generation timed out`) before the final `[DONE]`. Same timeout, two
surfaces.

## Configuration

Everything is environment variables; `app/config.py` is the source of
truth and validates at startup, so a bad value stops the process with
the offending variable named instead of failing later inside vLLM.

| Variable | Default | Notes |
|---|---|---|
| `ENGINE` | `auto` | `auto`, `vllm`, or `mock` |
| `MODEL_NAME` | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face model id |
| `SERVED_MODEL_NAME` | `llama-3.1-8b-instruct` | The name clients ask for |
| `GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU memory vLLM may use, weights + KV cache |
| `MAX_MODEL_LEN` | `8192` | Max context: prompt plus generation |
| `TENSOR_PARALLEL_SIZE` | `1` | GPUs per replica |
| `MAX_NUM_SEQS` | `256` | Max sequences in a running batch |
| `ENABLE_PREFIX_CACHING` | `true` | Reuse KV cache for shared prompt prefixes |
| `DTYPE` | `auto` | `auto`, `float16`, `bfloat16`, `float32`, `half` |
| `QUANTIZATION` | unset | `awq`, `gptq`, `fp8`, `squeezellm`; must match the checkpoint |
| `MAX_CONCURRENT_REQUESTS` | `64` | Gateway semaphore cap on in-flight generations |
| `REQUEST_TIMEOUT_SECONDS` | `120` | Per-request generation timeout |
| `MOCK_TOKEN_DELAY_SECONDS` | `0.01` | Mock engine only |

`DTYPE` and `QUANTIZATION` are case-insensitive — `BFLOAT16` and
`FP8` are spellings an operator writes, not config errors. Numeric
variables that don't parse fall back to their defaults rather than
crashing, which I went back and forth on; validation still catches
values that parse but are out of range.

## Metrics

The ones I actually watch:

- `llm_time_to_first_token_seconds` — TTFT, the latency a user feels
  before anything appears on screen.
- `llm_queue_wait_seconds` — time spent waiting for a generation slot
  on the gateway semaphore. This is the number that tells you whether
  slow responses mean "the model is slow" or "requests are queueing."
  Those need opposite fixes.
- `llm_requests_in_flight` — current generations. Also the autoscaling
  signal (more on that below).
- `llm_tokens_generated_total` / `llm_tokens_prompt_total` — throughput
  accounting. Streaming feeds these from the accumulated text, not a
  chunk count, because a vLLM delta isn't guaranteed to be one token.
- `llm_request_errors_total` — by kind: timeouts, not-ready, unknown
  model. A client pointed at the wrong gateway shows up here instead
  of vanishing.
- `llm_requests_total` and `llm_http_request_duration_seconds` —
  labelled by route template (`/v1/models/{model_id:path}`), not raw
  path. Labelling by raw path would mint a new time series for every
  model id anyone probes. Unmatched paths collapse into one
  `unmatched` series. Unhandled handler errors are counted here as
  500s — the middleware records them before re-raising, because a
  crashing engine that never shows up in the metrics is worse than
  no metrics at all. Client-supplied `X-Request-ID` values are only
  echoed back when they look like ids (1–128 chars of letters,
  digits, dot, dash, underscore); anything else is replaced with a
  fresh uuid rather than copied into every log line.

## Kubernetes

Manifests are in `k8s/`: Deployment, Service, ConfigMap, HPA. You need
the NVIDIA device plugin installed and GPU nodes labelled
`accelerator=nvidia-gpu`.

```bash
docker build -t gpu-llm-inference-vllm:latest .
# push to your registry, update the image in k8s/deployment.yaml
kubectl apply -f k8s/
kubectl get pods -l app=llm-gateway -w
kubectl port-forward svc/llm-gateway 8000:80
./scripts/smoke_test.sh
```

A few choices in there worth explaining. The Deployment requests
`nvidia.com/gpu: 1` and tolerates the GPU taint. There's a startup
probe with a generous failure threshold because model load on a cold
node takes minutes — weights download plus CUDA graph capture — and a
normal liveness probe would kill the pod mid-load. Weights are cached
on node-local storage (`hostPath`) so a pod restarting on the same node
doesn't re-download; for a multi-node fleet you'd want a shared PVC or
the weights baked into the image instead.

The HPA scales on `llm_requests_in_flight` (average 32 per pod, 1–4
replicas) via prometheus-adapter, not on GPU utilisation. Under
continuous batching the GPU sits near 100% even with an empty queue, so
utilisation tells you almost nothing about whether you need another
replica. Queue depth does. Scale-down has a 10-minute stabilization
window because GPU pods are slow to start and flapping is expensive.

I haven't run `kubectl apply` against a real cluster for this — the
manifests are YAML-validated and follow the patterns from project 2,
but treat the first apply as a test, not a formality.

## Benchmarks

```bash
python scripts/benchmark.py --url http://localhost:8000 \
    --requests 50 --concurrency 8 --max-tokens 256
```

It prints which engine answered first (from `/engine/info`), then TTFT
and latency percentiles plus aggregate tokens/sec. That first line
matters more than the rest.

On the mock engine, from my dev machine: 8 requests at concurrency 4,
32 tokens each — TTFT p50 16 ms, latency p50 344 ms, about 370
tokens/sec aggregate. Those numbers mostly measure the mock's
simulated 10 ms/token delay. They verify the harness works. They say
nothing about GPU performance, and I won't pretend otherwise. Run the
same command against a GPU deployment for numbers that mean something.

## Tests

```bash
pytest -q
# 50 passed
```

Everything runs against the mock engine. Coverage includes chat and
text completions, SSE streaming shape, determinism (same prompt in,
same text out), stop sequences, validation bounds, request-ID
propagation, and config parsing. A few tests exist because of specific
bugs I hit or could see coming:

- A stop sequence matching the first generated word truncates a
  completion to zero tokens. The streaming path must still send one
  terminal chunk with `finish_reason: "stop"` — a bare `[DONE]` leaves
  clients unable to tell an empty completion from a dropped stream.
  There's a test for exactly that.
- Streaming had no timeout originally; the JSON path 504'd but a hung
  stream held its connection and semaphore slot forever. Now both
  paths share a deadline, and a test drives the streaming timeout with
  a 50 ms budget.
- The smoke script used `head` to trim streaming output, which under
  `pipefail` turned curl's SIGPIPE into flaky failures. It uses `sed`
  now, which drains the stream. That one cost me some confused
  minutes.
- The model-retrieve route used a plain `{model_id}` segment, which
  can't match the slash in a Hugging Face id — so the gateway 404'd
  its own model when asked by the full name. Fixed with `:path`, and
  the unknown-model 404s from that route now count in
  `llm_request_errors_total` like the generation path's do.
- A crashing engine returned a 500 that the metrics never recorded:
  the middleware only counted responses it actually got back. It
  records the 500 first now, then re-raises. There's a test with an
  engine that raises on purpose.

## Where to look in the code

`app/engine.py` is the interesting file. `BaseEngine` is the contract;
`MockEngine` and `VLLMEngine` implement it. The vLLM import happens
inside `load()`, not at module top, so the package imports cleanly on
CPU-only machines and in CI. `build_engine()` holds the
auto/vllm/mock selection logic, including the fail-fast behaviour.

`app/main.py` has the HTTP layer: schemas, the request-context
middleware (request IDs, route-template metric labels), and the two
generation paths. `_stream_generation()` is where TTFT, token
accounting, and the streaming deadline live; both streaming endpoints
share it so chat and text completions can't drift apart.

`app/metrics.py` is just the Prometheus definitions, kept separate so
the metric set is readable at a glance. `app/config.py` is the
`Settings` dataclass with env parsing and validation.

## Known limits

- No GPU verification yet, as said up top. The vLLM wrapper follows
  the documented API, but "follows the documented API" and "runs" are
  different claims. Docker build and `kubectl apply` are likewise
  unrun in my dev environment, which has neither Docker nor a cluster.
- Chat messages are flattened into a plain `role: content` prompt
  rather than run through the model's chat template. Fine for the mock
  and for testing the gateway; on a real deployment you'd want the
  model's template applied, and output quality would suffer without
  it.
- Token counting is whitespace-based. Good enough for the mock's usage
  accounting, wrong in detail for a real tokenizer. On the vLLM path,
  usage numbers are estimates, not tokenizer counts.
- One model per replica, no auth, no rate limiting beyond the
  concurrency semaphore. It's a serving-layer exercise, not a
  multi-tenant platform.
- The HPA needs prometheus-adapter set up to expose
  `llm_requests_in_flight` as a custom metric. The manifest assumes
  it; the adapter config isn't in this repo.

## If something breaks

Pod stuck `Pending`: usually no GPU capacity or the
`accelerator=nvidia-gpu` label doesn't match your nodes. Check
`kubectl describe pod` events first.

`ENGINE=vllm but vLLM/CUDA not available` at startup: you're running
the CPU image, or the GPU isn't visible to the container. Use the CUDA
`Dockerfile` with `--gpus all`, or the device plugin on Kubernetes.

CUDA out of memory during startup: drop `GPU_MEMORY_UTILIZATION` to
0.85 or so, or shorten `MAX_MODEL_LEN`, and check `nvidia-smi` for
something else already holding the GPU.

`/ready` returning 503 for minutes on a cold start: that's normal.
Weights are downloading and CUDA graphs are being captured. Watch the
logs; the startup probe allows roughly ten minutes.

High TTFT under load: check `llm_queue_wait_seconds` before blaming
the model. If queue wait is the problem, raise `MAX_NUM_SEQS`, add
replicas, or shorten prompts. If queue wait is flat and TTFT is still
bad, then it really is generation.

Streams ending with a `generation timed out` error event: generation
ran past `REQUEST_TIMEOUT_SECONDS` mid-stream. Raise the timeout,
lower `max_tokens`, or check whether requests are starving for a
semaphore slot.

## Next

Project 4 (`ai-infrastructure-monitoring`) builds Prometheus/Grafana
dashboards and alerts over the signals this service emits — TTFT,
token throughput, in-flight requests, GPU utilisation. The metrics
were chosen with that in mind, so the two should line up.
