"""OpenAI-compatible gateway in front of vLLM.

Serves chat/text completions (streaming and not), model listing, and
the usual ops endpoints (/health, /ready, /metrics). On a GPU host the
engine is vLLM; anywhere else it's the mock from app.engine, so the
HTTP behaviour can be tested without a GPU. Metrics carry an engine
label so mock output is never mistaken for the real thing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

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


# A client-supplied request id ends up in every log line and back out
# in a response header, so only echo ids that look like ids. Anything
# else (spaces, punctuation soup, a 200-char blob) gets a fresh uuid
# instead of polluting the logs.
_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _record_request(request: Request, status_code: int, started: float) -> None:
    # Label by route template, not raw path — otherwise every probed
    # /v1/models/<anything> mints a new Prometheus series. Unmatched
    # paths collapse into one "unmatched" series.
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    metrics.REQUEST_COUNT.labels(
        endpoint=endpoint, status=str(status_code)
    ).inc()
    metrics.REQUEST_DURATION.labels(
        endpoint=endpoint, status=str(status_code)
    ).observe(time.perf_counter() - started)


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = incoming_id if _REQUEST_ID_OK.match(incoming_id) else uuid.uuid4().hex
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Record the 500 before re-raising, or unhandled handler
        # errors are invisible in the metrics — exactly the failures
        # the metrics exist to show.
        _record_request(request, 500, started)
        logger.exception(
            "request_id=%s method=%s path=%s unhandled handler error engine=%s",
            request_id,
            request.method,
            request.url.path,
            engine.name,
        )
        raise
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    _record_request(request, response.status_code, started)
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


def _reject_blank(value: str) -> str:
    # min_length=1 lets "   " through; a whitespace-only prompt is
    # an empty request wearing a disguise, and the engine would
    # happily burn a slot generating from nothing.
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _validate_stop(value: list[str] | str | None) -> list[str] | str | None:
    # OpenAI caps stop at 4 sequences. An empty string matches at
    # position 0 everywhere, which silently truncates every
    # completion to nothing — reject it instead of guessing.
    # Whitespace stops like "\n" are legitimate and stay allowed.
    stops = [value] if isinstance(value, str) else (value or [])
    if len(stops) > 4:
        raise ValueError("at most 4 stop sequences")
    if any(s == "" for s in stops):
        raise ValueError("stop sequences must not be empty")
    return value


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=32000)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        return _reject_blank(value)


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="")
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stop: list[str] | str | None = None
    stream: bool = False

    @field_validator("stop")
    @classmethod
    def stop_is_sane(cls, value: list[str] | str | None) -> list[str] | str | None:
        return _validate_stop(value)


class CompletionRequest(BaseModel):
    model: str = Field(default="")
    prompt: str = Field(..., min_length=1, max_length=32000)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stop: list[str] | str | None = None
    stream: bool = False

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        return _reject_blank(value)

    @field_validator("stop")
    @classmethod
    def stop_is_sane(cls, value: list[str] | str | None) -> list[str] | str | None:
        return _validate_stop(value)


def _normalize_stop(stop: list[str] | str | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return stop


def _chat_prompt(messages: list[ChatMessage]) -> str:
    """Flatten chat messages into one prompt.

    Deliberately not the model's chat template — a plain, fixed format
    keeps the mock engine and tests deterministic.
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
        # Count it: a stream of unknown-model 404s usually means a
        # client is pointed at the wrong gateway.
        metrics.REQUEST_ERRORS.labels(endpoint="generate", kind="unknown_model").inc()
        raise HTTPException(
            status_code=404,
            detail=f"model {requested!r} not served; available: {settings.served_model_name}",
        )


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
    """Cheap 'what is running here' probe for rollout checks.
    /engine/info has the deeper engine config."""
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


@app.get("/v1/models/{model_id:path}")
def retrieve_model(model_id: str):
    """OpenAI models.retrieve(). SDKs call this before sending
    traffic, so anything not served must 404, not return 200.

    The :path converter matters: the underlying HF id
    (meta-llama/Llama-3.1-8B-Instruct) contains a slash, and a plain
    {model_id} segment never matches it — clients asking by the
    full id got a 404 for a model that is in fact served.
    """
    if model_id not in {settings.served_model_name, settings.model_name}:
        metrics.REQUEST_ERRORS.labels(endpoint="models", kind="unknown_model").inc()
        raise HTTPException(
            status_code=404,
            detail=f"model {model_id!r} not served; available: {settings.served_model_name}",
        )
    return _model_object()


@asynccontextmanager
async def _acquire_slot():
    """Acquire a generation slot, timing the wait.

    The wait is the queue signal: it separates "slow model" from
    "waiting for a slot" when latency looks bad.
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
    """Stream engine chunks with slot, metrics, and a deadline.

    Both streaming endpoints share this so TTFT, token accounting and
    the timeout can't drift apart. Token counters come from the
    accumulated text, not a chunk count — a vLLM delta isn't
    necessarily one token. On timeout the partial text still counts;
    it was generated and already sent.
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
                # Headers are already sent, so no 504 here — surface
                # the timeout as an SSE error event before [DONE].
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
