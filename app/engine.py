"""The two inference engines behind one interface.

VLLMEngine wraps vLLM's AsyncLLMEngine and only imports vllm inside
load(), so this module works on CPU-only machines. MockEngine is a
deterministic CPU stand-in — same token-stream shape, stop reasons
and usage counts, no actual language modelling — so the gateway and
its tests run anywhere.

ENGINE=auto picks vLLM when CUDA + the vllm package are present and
falls back to the mock. ENGINE=vllm refuses to start without them:
crashing beats silently serving mock output in production.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.config import Settings

logger = logging.getLogger("engine")

# Mock vocabulary. Generation is seeded by the prompt hash, so the
# same prompt always yields the same completion.
_MOCK_VOCAB = (
    "the model serves tokens with continuous batching and paged attention "
    "so throughput stays high while latency remains predictable under load "
    "on gpu infrastructure with monitoring and autoscaling in production"
).split()


def count_tokens(text: str) -> int:
    """Rough whitespace token count (mock engine + usage estimates)."""
    return len(text.split()) if text.strip() else 0


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class TokenChunk:
    text: str
    token_index: int
    finish_reason: str | None = None  # set on the final chunk only


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"
    latency_seconds: float
    time_to_first_token_seconds: float


class BaseEngine:
    name: str = "base"
    ready: bool = False

    async def load(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        raise NotImplementedError

    def stream(self, req: GenerationRequest) -> AsyncIterator[TokenChunk]:
        raise NotImplementedError

    def info(self) -> dict:
        raise NotImplementedError


class MockEngine(BaseEngine):
    """Deterministic CPU stand-in with the same interface as vLLM."""

    name = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ready = False
        self._load_seconds = 0.0

    async def load(self) -> None:
        started = time.perf_counter()
        # Tiny delay so /ready's 503-until-loaded path gets exercised.
        await asyncio.sleep(0.01)
        self._load_seconds = time.perf_counter() - started
        self.ready = True
        logger.info("mock engine ready (no GPU/vLLM in this environment)")

    def _completion_tokens(self, req: GenerationRequest) -> list[str]:
        digest = hashlib.sha256(req.prompt.encode("utf-8")).hexdigest()
        seed = int(digest[:8], 16)
        tokens: list[str] = []
        for i in range(req.max_tokens):
            tokens.append(_MOCK_VOCAB[(seed + i * 7) % len(_MOCK_VOCAB)])
        text = " ".join(tokens)
        for stop in req.stop:
            if stop and stop in text:
                text = text.split(stop)[0].rstrip()
                return text.split() if text else []
        return tokens

    async def stream(self, req: GenerationRequest) -> AsyncIterator[TokenChunk]:
        if not self.ready:
            raise RuntimeError("engine not loaded")
        tokens = self._completion_tokens(req)
        finish = "length" if len(tokens) >= req.max_tokens else "stop"
        if not tokens:
            # Stop matched at position 0: still send a terminal chunk
            # with finish_reason, or clients can't tell an empty
            # completion from a dropped stream.
            yield TokenChunk(text="", token_index=0, finish_reason="stop")
            return
        for idx, tok in enumerate(tokens):
            if self.settings.mock_token_delay_seconds > 0:
                await asyncio.sleep(self.settings.mock_token_delay_seconds)
            piece = tok if idx == 0 else f" {tok}"
            yield TokenChunk(
                text=piece,
                token_index=idx,
                finish_reason=finish if idx == len(tokens) - 1 else None,
            )

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        started = time.perf_counter()
        ttft: float | None = None
        pieces: list[str] = []
        finish = "stop"
        async for chunk in self.stream(req):
            if ttft is None:
                ttft = time.perf_counter() - started
            pieces.append(chunk.text)
            if chunk.finish_reason:
                finish = chunk.finish_reason
        text = "".join(pieces)
        return GenerationResult(
            text=text,
            prompt_tokens=count_tokens(req.prompt),
            completion_tokens=count_tokens(text),
            finish_reason=finish,
            latency_seconds=time.perf_counter() - started,
            time_to_first_token_seconds=ttft or 0.0,
        )

    def info(self) -> dict:
        return {
            "engine": self.name,
            "ready": self.ready,
            "model": self.settings.served_model_name,
            "device": "cpu (mock)",
            "load_seconds": round(self._load_seconds, 4),
            "note": "deterministic stand-in — install vLLM + CUDA GPU for real inference",
        }


class VLLMEngine(BaseEngine):
    """vLLM AsyncLLMEngine wrapper. GPU hosts only; vllm is imported
    inside load() so this module stays importable without it."""

    name = "vllm"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ready = False
        self._engine = None
        self._load_seconds = 0.0

    async def load(self) -> None:
        started = time.perf_counter()
        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine
        except ImportError as exc:  # pragma: no cover - GPU hosts only
            raise RuntimeError(
                "vllm package not installed; pip install -r requirements-gpu.txt "
                "on a CUDA host, or set ENGINE=mock"
            ) from exc
        args = AsyncEngineArgs(
            model=self.settings.model_name,
            gpu_memory_utilization=self.settings.gpu_memory_utilization,
            max_model_len=self.settings.max_model_len,
            tensor_parallel_size=self.settings.tensor_parallel_size,
            dtype=self.settings.dtype,
            quantization=self.settings.quantization,
            max_num_seqs=self.settings.max_num_seqs,
            enable_prefix_caching=self.settings.enable_prefix_caching,
        )
        self._engine = AsyncLLMEngine.from_engine_args(args)
        self._load_seconds = time.perf_counter() - started
        self.ready = True
        logger.info(
            "vLLM engine ready: model=%s tp=%s gpu_mem_util=%.2f",
            self.settings.model_name,
            self.settings.tensor_parallel_size,
            self.settings.gpu_memory_utilization,
        )

    async def stream(self, req: GenerationRequest) -> AsyncIterator[TokenChunk]:  # pragma: no cover
        if self._engine is None:
            raise RuntimeError("engine not loaded")
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stop=req.stop or None,
        )
        emitted = 0
        async for output in self._engine.generate(req.prompt, params, req.request_id):
            text = output.outputs[0].text
            delta = text[emitted:]
            emitted = len(text)
            finish = output.outputs[0].finish_reason if output.finished else None
            if delta or finish:
                yield TokenChunk(text=delta, token_index=emitted, finish_reason=finish)

    async def generate(self, req: GenerationRequest) -> GenerationResult:  # pragma: no cover
        started = time.perf_counter()
        ttft: float | None = None
        pieces: list[str] = []
        finish = "stop"
        async for chunk in self.stream(req):
            if ttft is None and chunk.text:
                ttft = time.perf_counter() - started
            pieces.append(chunk.text)
            if chunk.finish_reason:
                finish = chunk.finish_reason
        text = "".join(pieces)
        return GenerationResult(
            text=text,
            prompt_tokens=count_tokens(req.prompt),
            completion_tokens=count_tokens(text),
            finish_reason=finish,
            latency_seconds=time.perf_counter() - started,
            time_to_first_token_seconds=ttft or 0.0,
        )

    def info(self) -> dict:
        return {
            "engine": self.name,
            "ready": self.ready,
            "model": self.settings.served_model_name,
            "device": f"cuda x{self.settings.tensor_parallel_size} (tensor parallel)",
            "load_seconds": round(self._load_seconds, 4),
            "gpu_memory_utilization": self.settings.gpu_memory_utilization,
            "max_model_len": self.settings.max_model_len,
            "max_num_seqs": self.settings.max_num_seqs,
            "prefix_caching": self.settings.enable_prefix_caching,
        }


def _vllm_available() -> bool:
    """True when the vllm package imports and a CUDA device is visible."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
    except Exception:
        return False
    try:
        import vllm  # noqa: F401
    except Exception:
        return False
    return True


def build_engine(settings: Settings) -> BaseEngine:
    """Pick the engine per settings; ENGINE=vllm fails fast (no silent mock)."""
    if settings.engine == "mock":
        return MockEngine(settings)
    if settings.engine == "vllm":
        if not _vllm_available():
            raise RuntimeError(
                "ENGINE=vllm but vLLM/CUDA not available on this host. "
                "Install requirements-gpu.txt on a GPU machine, or use ENGINE=mock."
            )
        return VLLMEngine(settings)
    # auto
    if _vllm_available():
        logger.info("ENGINE=auto: vLLM + CUDA detected")
        return VLLMEngine(settings)
    logger.warning("ENGINE=auto: no vLLM/CUDA here — using deterministic mock engine")
    return MockEngine(settings)
