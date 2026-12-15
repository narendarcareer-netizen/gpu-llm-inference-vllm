"""Prometheus metrics for the inference gateway.

The metric set mirrors what you watch on a real vLLM deployment:
request volume/errors, time-to-first-token (TTFT — the latency users
feel), end-to-end latency, token throughput, and in-flight requests
(the queue signal that drives autoscaling). vLLM itself also exposes
engine-level metrics on its own /metrics; these gateway metrics cover
the HTTP surface in front of it.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "llm_requests_total",
    "Total LLM API requests",
    ["endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "llm_http_request_duration_seconds",
    "HTTP request duration by route template and status",
    ["endpoint", "status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
REQUEST_ERRORS = Counter(
    "llm_request_errors_total",
    "Total LLM API errors by kind",
    ["endpoint", "kind"],
)
TTFT = Histogram(
    "llm_time_to_first_token_seconds",
    "Time to first generated token",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
LATENCY = Histogram(
    "llm_request_latency_seconds",
    "End-to-end request latency",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
TOKENS_GENERATED = Counter(
    "llm_tokens_generated_total",
    "Completion tokens generated",
    ["model"],
)
TOKENS_PROMPT = Counter(
    "llm_tokens_prompt_total",
    "Prompt tokens processed",
    ["model"],
)
IN_FLIGHT = Gauge(
    "llm_requests_in_flight",
    "Requests currently being served",
)
QUEUE_WAIT = Histogram(
    "llm_queue_wait_seconds",
    "Time requests spent waiting for a generation slot (semaphore queue)",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
ENGINE_INFO = Gauge(
    "llm_engine_ready",
    "1 when the inference engine is loaded and serving",
    ["engine", "model"],
)
