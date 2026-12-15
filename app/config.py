"""Runtime configuration for the vLLM inference gateway.

All knobs come from environment variables so the same image runs on a
laptop (CPU mock engine), a single-GPU workstation, or an EKS GPU node
group without code changes. Defaults mirror a small production setup:
a 7-8B instruct model served with vLLM's continuous batching.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- model / engine -------------------------------------------------
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    served_model_name: str = "llama-3.1-8b-instruct"
    # "auto" -> use vLLM when a CUDA GPU + vllm package are present,
    # otherwise fall back to the deterministic CPU mock engine.
    engine: str = "auto"  # auto | vllm | mock
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 8192
    tensor_parallel_size: int = 1
    dtype: str = "auto"
    quantization: str | None = None  # e.g. "awq", "gptq", "fp8"
    max_num_seqs: int = 256
    enable_prefix_caching: bool = True

    # --- gateway ---------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    max_concurrent_requests: int = 64
    request_timeout_seconds: float = 120.0
    # Mock engine only: simulated per-token delay so streaming/TTFT
    # behaviour is visible without a GPU.
    mock_token_delay_seconds: float = 0.01

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_name=os.environ.get("MODEL_NAME", cls.model_name),
            served_model_name=os.environ.get("SERVED_MODEL_NAME", cls.served_model_name),
            engine=os.environ.get("ENGINE", cls.engine).lower(),
            gpu_memory_utilization=_get_float(
                "GPU_MEMORY_UTILIZATION", cls.gpu_memory_utilization
            ),
            max_model_len=_get_int("MAX_MODEL_LEN", cls.max_model_len),
            tensor_parallel_size=_get_int(
                "TENSOR_PARALLEL_SIZE", cls.tensor_parallel_size
            ),
            # Normalize case like ENGINE above: DTYPE=BFLOAT16 or
            # QUANTIZATION=FP8 are operator spellings, not config
            # errors, and vLLM expects the lowercase forms.
            dtype=os.environ.get("DTYPE", cls.dtype).lower(),
            quantization=(os.environ.get("QUANTIZATION") or "").lower() or None,
            max_num_seqs=_get_int("MAX_NUM_SEQS", cls.max_num_seqs),
            enable_prefix_caching=_get_bool(
                "ENABLE_PREFIX_CACHING", cls.enable_prefix_caching
            ),
            host=os.environ.get("HOST", cls.host),
            port=_get_int("PORT", cls.port),
            max_concurrent_requests=_get_int(
                "MAX_CONCURRENT_REQUESTS", cls.max_concurrent_requests
            ),
            request_timeout_seconds=_get_float(
                "REQUEST_TIMEOUT_SECONDS", cls.request_timeout_seconds
            ),
            mock_token_delay_seconds=_get_float(
                "MOCK_TOKEN_DELAY_SECONDS", cls.mock_token_delay_seconds
            ),
        )

    def validate(self) -> list[str]:
        """Return a list of configuration problems (empty == valid)."""
        problems: list[str] = []
        # An empty model identity breaks every model check downstream
        # (/v1/models would advertise "", _check_model would 404
        # everything) — fail at startup with the env var named.
        if not self.model_name.strip():
            problems.append("MODEL_NAME must not be empty")
        if not self.served_model_name.strip():
            problems.append("SERVED_MODEL_NAME must not be empty")
        if not self.host.strip():
            problems.append("HOST must not be empty")
        if self.engine not in {"auto", "vllm", "mock"}:
            problems.append(f"ENGINE must be auto|vllm|mock, got {self.engine!r}")
        if not (0.1 <= self.gpu_memory_utilization <= 1.0):
            problems.append(
                f"GPU_MEMORY_UTILIZATION must be in [0.1, 1.0], got {self.gpu_memory_utilization}"
            )
        if self.max_model_len < 256:
            problems.append(f"MAX_MODEL_LEN too small: {self.max_model_len}")
        if self.tensor_parallel_size < 1:
            problems.append(
                f"TENSOR_PARALLEL_SIZE must be >= 1, got {self.tensor_parallel_size}"
            )
        if self.max_num_seqs < 1:
            problems.append(f"MAX_NUM_SEQS must be >= 1, got {self.max_num_seqs}")
        if self.max_concurrent_requests < 1:
            problems.append(
                f"MAX_CONCURRENT_REQUESTS must be >= 1, got {self.max_concurrent_requests}"
            )
        if self.quantization is not None and self.quantization not in {
            "awq",
            "gptq",
            "fp8",
            "squeezellm",
        }:
            problems.append(f"unsupported QUANTIZATION: {self.quantization!r}")
        # A non-positive timeout would make every generation 504 (or
        # hang forever, depending on the path) — fail at startup instead.
        if self.request_timeout_seconds <= 0:
            problems.append(
                f"REQUEST_TIMEOUT_SECONDS must be > 0, got {self.request_timeout_seconds}"
            )
        if not (1 <= self.port <= 65535):
            problems.append(f"PORT must be in [1, 65535], got {self.port}")
        if self.mock_token_delay_seconds < 0:
            problems.append(
                f"MOCK_TOKEN_DELAY_SECONDS must be >= 0, got {self.mock_token_delay_seconds}"
            )
        # vLLM accepts these dtypes; anything else fails deep inside
        # engine startup with a far less clear error.
        if self.dtype not in {"auto", "float16", "bfloat16", "float32", "half"}:
            problems.append(f"unsupported DTYPE: {self.dtype!r}")
        return problems
