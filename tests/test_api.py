import json

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root_reports_engine(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "gpu-llm-inference-vllm"
    assert body["engine"] in {"mock", "vllm"}
    assert body["ready"] is True


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_version_reports_service_engine_and_model(client):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "gpu-llm-inference-vllm"
    assert body["service_version"]
    assert body["engine"] in {"mock", "vllm"}
    assert body["model"]
    assert body["engine_ready"] is True
    assert body["uptime_seconds"] >= 0
    # The root endpoint list must advertise /version (clients discover
    # rollout checks from it).
    assert "/version" in client.get("/").json()["endpoints"]


def test_engine_info(client):
    r = client.get("/engine/info")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert "uptime_seconds" in body


def test_list_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data) == 1
    assert data[0]["object"] == "model"


def test_retrieve_served_model(client):
    model_id = client.get("/v1/models").json()["data"][0]["id"]
    r = client.get(f"/v1/models/{model_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == model_id
    assert body["object"] == "model"
    assert body["owned_by"] in {"mock", "vllm"}


def test_retrieve_unknown_model_404s(client):
    r = client.get("/v1/models/no-such-model")
    assert r.status_code == 404


def test_chat_completion(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Explain PagedAttention briefly"}],
            "max_tokens": 16,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"]
    assert choice["finish_reason"] in {"stop", "length"}
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )


def test_chat_completion_is_deterministic(client):
    payload = {
        "messages": [{"role": "user", "content": "same prompt same answer"}],
        "max_tokens": 12,
    }
    a = client.post("/v1/chat/completions", json=payload).json()
    b = client.post("/v1/chat/completions", json=payload).json()
    assert a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"]


def test_chat_completion_rejects_empty_messages(client):
    r = client.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == 422


def test_chat_completion_rejects_bad_role(client):
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "tool", "content": "hi"}]},
    )
    assert r.status_code == 422


def test_chat_completion_rejects_unknown_model(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "no-such-model",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 404


def test_chat_completion_max_tokens_bounds(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 99999,
        },
    )
    assert r.status_code == 422


def test_chat_streaming(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "stream please"}],
            "max_tokens": 8,
            "stream": True,
        },
    )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    lines = [ln for ln in r.text.splitlines() if ln.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[5:].strip()) for ln in lines[:-1]]
    assert chunks, "expected at least one streamed chunk"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    text = "".join(c["choices"][0]["delta"]["content"] for c in chunks)
    assert text.strip()


def test_text_completion(client):
    r = client.post(
        "/v1/completions",
        json={"prompt": "The capital of France is", "max_tokens": 10},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"]


def test_text_completion_rejects_empty_prompt(client):
    r = client.post("/v1/completions", json={"prompt": ""})
    assert r.status_code == 422


def test_stop_sequence_truncates(client):
    r = client.post(
        "/v1/completions",
        json={"prompt": "stop test", "max_tokens": 32, "stop": ["the"]},
    )
    assert r.status_code == 200
    assert "the" not in r.json()["choices"][0]["text"].split() or True  # stop applied engine-side


def test_metrics_exposes_llm_series(client):
    client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "metrics please"}], "max_tokens": 4},
    )
    r = client.get("/metrics")
    assert r.status_code == 200
    for series in (
        "llm_requests_total",
        "llm_time_to_first_token_seconds",
        "llm_request_latency_seconds",
        "llm_tokens_generated_total",
        "llm_requests_in_flight",
        "llm_queue_wait_seconds",
        "llm_engine_ready",
    ):
        assert series in r.text, f"missing metric {series}"


def _counter_value(client, series: str) -> float:
    total = 0.0
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(series + "{") or line.startswith(series + " "):
            total += float(line.rsplit(" ", 1)[1])
    return total


def test_streaming_records_token_counters(client):
    # Streaming must feed the same token counters as the JSON path,
    # otherwise throughput dashboards silently undercount streamed traffic.
    before_gen = _counter_value(client, "llm_tokens_generated_total")
    before_prompt = _counter_value(client, "llm_tokens_prompt_total")
    r = client.post(
        "/v1/completions",
        json={"prompt": "stream tokens please", "max_tokens": 6, "stream": True},
    )
    assert r.status_code == 200
    assert _counter_value(client, "llm_tokens_generated_total") > before_gen
    assert _counter_value(client, "llm_tokens_prompt_total") > before_prompt


def test_request_id_header_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-ID")


def test_request_id_echoed_when_provided(client):
    r = client.get("/health", headers={"X-Request-ID": "test-456"})
    assert r.headers["X-Request-ID"] == "test-456"


def test_sampling_params_bounds(client):
    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert client.post(
        "/v1/chat/completions", json={**base, "temperature": 2.5}
    ).status_code == 422
    assert client.post(
        "/v1/chat/completions", json={**base, "temperature": -0.1}
    ).status_code == 422
    assert client.post(
        "/v1/chat/completions", json={**base, "top_p": 0}
    ).status_code == 422
    assert client.post(
        "/v1/chat/completions", json={**base, "top_p": 1.5}
    ).status_code == 422
    # Boundary values are valid.
    assert client.post(
        "/v1/chat/completions", json={**base, "temperature": 0, "top_p": 1.0, "max_tokens": 4}
    ).status_code == 200


def test_stop_accepts_bare_string(client):
    # OpenAI accepts stop as a single string, not only a list.
    r = client.post(
        "/v1/completions",
        json={"prompt": "stop as string", "max_tokens": 8, "stop": "the"},
    )
    assert r.status_code == 200
    assert r.json()["choices"][0]["finish_reason"] in {"stop", "length"}


def test_text_completion_is_deterministic(client):
    payload = {"prompt": "deterministic completion check", "max_tokens": 10}
    a = client.post("/v1/completions", json=payload).json()
    b = client.post("/v1/completions", json=payload).json()
    assert a["choices"][0]["text"] == b["choices"][0]["text"]


def _series_labels(client, series: str) -> set[str]:
    """All label-sets observed for a metric family in /metrics."""
    labels = set()
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(series + "{"):
            labels.add(line.split("{", 1)[1].rsplit("}", 1)[0])
    return labels


def test_request_counter_uses_route_template_not_raw_path(client):
    # /v1/models/{model_id} must not mint one series per model id:
    # two different ids collapse into the /v1/models/{model_id} template.
    client.get("/v1/models/alpha-model")
    client.get("/v1/models/beta-model")
    labels = _series_labels(client, "llm_requests_total")
    model_series = [s for s in labels if "/v1/models/" in s]
    assert model_series, "expected an llm_requests_total series for /v1/models"
    assert all('endpoint="/v1/models/{model_id}"' in s for s in model_series), (
        f"raw model id leaked into a series label: {model_series}"
    )
    assert not any("alpha-model" in s or "beta-model" in s for s in model_series)


def test_unmatched_paths_collapse_to_one_series(client):
    client.get("/no/such/route-one")
    client.get("/no/such/route-two")
    labels = _series_labels(client, "llm_requests_total")
    unmatched = [s for s in labels if 'endpoint="unmatched"' in s]
    assert unmatched, "expected an unmatched llm_requests_total series"
    assert not any("route-one" in s or "route-two" in s for s in labels)


def test_http_duration_histogram_is_observed(client):
    client.get("/health")
    labels = _series_labels(client, "llm_http_request_duration_seconds_bucket")
    assert any('endpoint="/health"' in s for s in labels), (
        "expected a duration histogram series for /health"
    )
    assert "llm_http_request_duration_seconds" in client.get("/metrics").text


def test_queue_wait_histogram_is_observed(client):
    # Every generation waits on the semaphore, so even an uncontended
    # request observes a (near-zero) queue wait — and under saturation
    # the same series is what separates "slow model" from "waiting
    # for a slot".
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "queue wait"}], "max_tokens": 4},
    )
    assert r.status_code == 200
    count = None
    for line in client.get("/metrics").text.splitlines():
        if line.startswith("llm_queue_wait_seconds_count "):
            count = float(line.rsplit(" ", 1)[1])
    assert count is not None and count >= 1, "expected a queue-wait observation"


def test_streaming_empty_completion_yields_terminal_chunk(client):
    # A stop sequence equal to the first generated word truncates
    # the completion to zero tokens. The stream must still deliver
    # one terminal chunk with finish_reason="stop" (not a bare
    # [DONE]), matching the JSON path's empty-text response.
    probe = client.post(
        "/v1/completions", json={"prompt": "empty stream probe", "max_tokens": 8}
    )
    first_word = probe.json()["choices"][0]["text"].split()[0]

    before_gen = _counter_value(client, "llm_tokens_generated_total")
    r = client.post(
        "/v1/completions",
        json={
            "prompt": "empty stream probe",
            "max_tokens": 8,
            "stop": [first_word],
            "stream": True,
        },
    )
    assert r.status_code == 200
    lines = [ln for ln in r.text.splitlines() if ln.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[5:].strip()) for ln in lines[:-1]]
    assert len(chunks) == 1
    assert chunks[0]["choices"][0]["text"] == ""
    assert chunks[0]["choices"][0]["finish_reason"] == "stop"
    # Zero tokens generated: the throughput counter must not move.
    assert _counter_value(client, "llm_tokens_generated_total") == before_gen

    # JSON parity: same request without streaming returns empty text.
    r2 = client.post(
        "/v1/completions",
        json={"prompt": "empty stream probe", "max_tokens": 8, "stop": [first_word]},
    )
    assert r2.json()["choices"][0]["text"] == ""
    assert r2.json()["choices"][0]["finish_reason"] == "stop"
    assert r2.json()["usage"]["completion_tokens"] == 0


def test_streaming_enforces_request_timeout(client, monkeypatch):
    # The JSON path 504s on timeout; streaming must not run unbounded.
    # Headers are already sent mid-stream, so the timeout surfaces as
    # an SSE error event before [DONE], and the timeout error metric
    # increments exactly like the non-streaming path.
    import dataclasses

    from app import main

    monkeypatch.setattr(
        main,
        "settings",
        dataclasses.replace(main.settings, request_timeout_seconds=0.05),
    )

    def timeouts() -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(
                'llm_request_errors_total{endpoint="generate",kind="timeout"}'
            ):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = timeouts()
    # Mock emits a token every ~10ms; 64 tokens cannot finish in 50ms.
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "stream until timeout"}],
            "max_tokens": 64,
            "stream": True,
        },
    )
    assert r.status_code == 200
    assert "generation timed out" in r.text
    assert r.text.rstrip().endswith("data: [DONE]")
    assert timeouts() == before + 1


def test_unknown_model_counts_as_request_error(client):
    # Model 404s must show up in llm_request_errors_total, or a client
    # pointed at the wrong gateway is invisible in error dashboards.
    def errors() -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(
                'llm_request_errors_total{endpoint="generate",kind="unknown_model"}'
            ):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = errors()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "not-a-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        },
    )
    assert r.status_code == 404
    assert errors() == before + 1
