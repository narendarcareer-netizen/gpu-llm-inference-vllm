"""OpenAI-compatible LLM inference gateway in front of vLLM.

Exposes the subset of the OpenAI API that real clients use —
``POST /v1/chat/completions`` (streaming + non-streaming),
``POST /v1/completions``, ``GET /v1/models`` — plus the operational
surface a platform team needs: ``/health``, ``/ready``, ``/metrics``,
``/engine/info``.

On a GPU host the engine is vLLM (continuous batching, PagedAttention,
prefix caching). Anywhere else it is the deterministic mock engine, so
the full HTTP/streaming/metrics behaviour can be developed and tested
without a GPU. The ``engine`` label on every metric says which one is
serving — mock output is never passed off as model output.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app import metrics
from app.config import Settings
from app.engine import BaseEngine, GenerationRequest, build_engine, count_tokens

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("gateway")

settings = Settings.from_env()
problems = settings.validate()
if problems:
    raise SystemExit(f"invalid configuration: {'; '.join(problems)}")

engine: BaseEngine = build_engine(settings)
_semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
_started_at = time.time()

SERVICE_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await engine.load()
    metrics.ENGINE_INFO.labels(
        engine=engine.name, model=settings.served_model_name
    ).set(1 if engine.ready else 0)
    yield


app = FastAPI(
    title="gpu-llm-inference-vllm",
    description="OpenAI-compatible gateway serving an LLM with vLLM on GPU",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    # Label by route template, not raw path: a 404 scan (or a client
    # probing /v1/models/<anything>) would otherwise mint a new
    # Prometheus series per path and blow up cardinality. Unmatched
    # requests collapse into one "unmatched" series.
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    metrics.REQUEST_COUNT.labels(
        endpoint=endpoint, status=str(response.status_code)
    ).inc()
    metrics.REQUEST_DURATION.labels(
        endpoint=endpoint, status=str(response.status_code)
    ).observe((time.perf_counter() - started))
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s engine=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
        engine.name,
    )
    return response


# --------------------------------------------------------------------------
# Request/response schemas (OpenAI-compatible subset)
# --------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=32000)


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="")
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stop: list[str] | str | None = None
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = Field(default="")
    prompt: str = Field(..., min_length=1, max_length=32000)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stop: list[str] | str | None = None
    stream: bool = False


def _normalize_stop(stop: list[str] | str | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return stop


def _chat_prompt(messages: list[ChatMessage]) -> str:
    """Flatten chat messages into a single prompt for the engine.

    A real deployment applies the model's chat template (vLLM does
    this server-side when you use its OpenAI server). The gateway
    keeps a simple, explicit format so the mock engine and tests stay
    deterministic.
    """
    parts = [f"{m.role}: {m.content}" for m in messages]
    parts.append("assistant:")
    return "\n".join(parts)


def _require_ready() -> None:
    if not engine.ready:
        metrics.REQUEST_ERRORS.labels(endpoint="*", kind="not_ready").inc()
        raise HTTPException(status_code=503, detail="engine not loaded")


def _check_model(requested: str) -> None:
    if requested and requested not in {settings.served_model_name, settings.model_name}:
        # A 404 for a model we do not serve is a client error, but it
        # is also the cheapest signal that a client is pointed at the
        # wrong gateway — count it instead of letting it vanish from
        # the error metrics (timeouts and not-ready already count).
        metrics.REQUEST_ERRORS.labels(endpoint="generate", kind="unknown_model").inc()
        raise HTTPException(
            status_code=404,
            detail=f"model {requested!r} not served; available: {settings.served_model_name}",
        )


# --------------------------------------------------------------------------
# Operational endpoints
# --------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "gpu-llm-inference-vllm",
        "engine": engine.name,
        "model": settings.served_model_name,
        "ready": engine.ready,
        "endpoints": [
            "/health",
            "/ready",
            "/version",
            "/engine/info",
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/metrics",
        ],
    }


@app.get("/health")
def health():
    """Liveness: the process is up. Does not check the engine."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: engine loaded (on GPU hosts this includes model load)."""
    if not engine.ready:
        raise HTTPException(status_code=503, detail="engine not loaded")
    return {"status": "ready", "engine": engine.name, "model": settings.served_model_name}


@app.get("/version")
def version():
    """Build/version identity for rollout checks: which gateway build,
    which engine, and which model this pod is actually serving, plus
    uptime. /engine/info carries the deep engine config; this is the
    cheap 'what is running here' probe (same shape as the other
    portfolio services)."""
    return {
        "service": "gpu-llm-inference-vllm",
        "service_version": SERVICE_VERSION,
        "engine": engine.name,
        "model": settings.served_model_name,
        "engine_ready": engine.ready,
        "uptime_seconds": round(time.time() - _started_at, 1),
    }


@app.get("/engine/info")
def engine_info():
    info = engine.info()
    info["uptime_seconds"] = round(time.time() - _started_at, 1)
    info["max_concurrent_requests"] = settings.max_concurrent_requests
    return info


@app.get("/metrics")
def prometheus_metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --------------------------------------------------------------------------
# OpenAI-compatible endpoints
# --------------------------------------------------------------------------
def _model_object() -> dict:
    return {
        "id": settings.served_model_name,
        "object": "model",
        "created": int(_started_at),
        "owned_by": "vllm" if engine.name == "vllm" else "mock",
    }


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [_model_object()]}


@app.get("/v1/models/{model_id}")
def retrieve_model(model_id: str):
    """OpenAI ``models.retrieve()`` — SDKs call this to verify a model
    exists before sending traffic, so it must 404 (not 200 with the
    wrong model) for anything this gateway does not serve."""
    if model_id not in {settings.served_model_name, settings.model_name}:
        raise HTTPException(
            status_code=404,
            detail=f"model {model_id!r} not served; available: {settings.served_model_name}",
        )
    return _model_object()


@asynccontextmanager
async def _acquire_slot():
    """Time the wait for a generation slot and observe it.

    ``max_concurrent_requests`` bounds in-flight generations; when the
    gateway is saturated, requests queue on the semaphore with no
    visibility. The wait is the queue signal an autoscaler wants, and
    it separates "slow model" from "waiting for a slot" in latency
    dashboards.
    """
    started = time.perf_counter()
    await _semaphore.acquire()
    try:
        metrics.QUEUE_WAIT.observe(time.perf_counter() - started)
        yield
    finally:
        _semaphore.release()


class _GenerationTimeout(Exception):
    """A streaming generation exceeded REQUEST_TIMEOUT_SECONDS."""


async def _stream_generation(gen: GenerationRequest, prompt: str):
    """Yield engine chunks with slot, metrics, and timeout handling.

    The non-streaming path enforces the request timeout with
    ``asyncio.wait_for``; streaming previously had no deadline at
    all, so a hung engine held the connection (and a concurrency
    slot) forever. Both streaming endpoints share this helper so
    TTFT, latency, token accounting, and the deadline cannot drift
    apart between chat and text completions.

    Token counters are fed from the accumulated text, not a chunk
    count: a vLLM delta can carry more (or less) than one token, and
    counting chunks would silently skew throughput. On timeout the
    partial text still counts — those tokens were generated and
    already sent to the client — and latency is observed so the
    histogram shows the timeout mass instead of hiding it.
    """
    async with _acquire_slot():
        metrics.IN_FLIGHT.inc()
        started = time.perf_counter()
        deadline = started + settings.request_timeout_seconds
        ttft_seen = False
        generated_text = ""
        try:
            stream = engine.stream(gen).__aiter__()
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise _GenerationTimeout
                try:
                    chunk = await asyncio.wait_for(
                        stream.__anext__(), timeout=remaining
                    )
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    raise _GenerationTimeout from None
                if not ttft_seen and chunk.text:
                    metrics.TTFT.observe(time.perf_counter() - started)
                    ttft_seen = True
                generated_text += chunk.text
                yield chunk
        except _GenerationTimeout:
            metrics.REQUEST_ERRORS.labels(
                endpoint="generate", kind="timeout"
            ).inc()
            raise
        finally:
            metrics.LATENCY.observe(time.perf_counter() - started)
            metrics.TOKENS_GENERATED.labels(
                model=settings.served_model_name
            ).inc(count_tokens(generated_text))
            metrics.TOKENS_PROMPT.labels(
                model=settings.served_model_name
            ).inc(count_tokens(prompt))
            metrics.IN_FLIGHT.dec()


async def _run_generation(req: GenerationRequest):
    async with _acquire_slot():
        metrics.IN_FLIGHT.inc()
        try:
            result = await asyncio.wait_for(
                engine.generate(req), timeout=settings.request_timeout_seconds
            )
        except asyncio.TimeoutError:
            metrics.REQUEST_ERRORS.labels(endpoint="generate", kind="timeout").inc()
            raise HTTPException(status_code=504, detail="generation timed out")
        finally:
            metrics.IN_FLIGHT.dec()
    metrics.TTFT.observe(result.time_to_first_token_seconds)
    metrics.LATENCY.observe(result.latency_seconds)
    metrics.TOKENS_GENERATED.labels(model=settings.served_model_name).inc(
        result.completion_tokens
    )
    metrics.TOKENS_PROMPT.labels(model=settings.served_model_name).inc(
        result.prompt_tokens
    )
    return result


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest):
    _require_ready()
    _check_model(body.model)
    prompt = _chat_prompt(body.messages)
    gen = GenerationRequest(
        prompt=prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        stop=_normalize_stop(body.stop),
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if body.stream:
        async def event_stream():
            try:
                async for chunk in _stream_generation(gen, prompt):
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": settings.served_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk.text},
                                "finish_reason": chunk.finish_reason,
                            }
                        ],
                    }
                    yield _sse(payload)
            except _GenerationTimeout:
                # Headers are already sent, so the 504 the JSON path
                # returns is impossible here — surface the timeout
                # as an SSE error event before [DONE] instead of
                # silently truncating the stream.
                yield _sse(
                    {
                        "error": {
                            "message": "generation timed out",
                            "type": "timeout",
                            "code": 504,
                        }
                    }
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = await _run_generation(gen)
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": settings.served_model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
        }
    )


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    _require_ready()
    _check_model(body.model)
    gen = GenerationRequest(
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        stop=_normalize_stop(body.stop),
    )
    completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if body.stream:
        async def event_stream():
            try:
                async for chunk in _stream_generation(gen, body.prompt):
                    payload = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": settings.served_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "text": chunk.text,
                                "finish_reason": chunk.finish_reason,
                            }
                        ],
                    }
                    yield _sse(payload)
            except _GenerationTimeout:
                yield _sse(
                    {
                        "error": {
                            "message": "generation timed out",
                            "type": "timeout",
                            "code": 504,
                        }
                    }
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = await _run_generation(gen)
    return JSONResponse(
        {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": settings.served_model_name,
            "choices": [
                {
                    "index": 0,
                    "text": result.text,
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
        }
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
