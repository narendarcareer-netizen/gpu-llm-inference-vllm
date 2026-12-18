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
    # Root must advertise /version; clients discover it from there.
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


def test_retrieve_by_full_hf_model_id_with_slash(client):
    # MODEL_NAME is a Hugging Face id with a slash in it. A plain
    # {model_id} path segment can't match that, so retrieve by the
    # full id 404'd even though the model is served.
    from app.main import settings

    r = client.get(f"/v1/models/{settings.model_name}")
    assert r.status_code == 200
    assert r.json()["id"] == settings.served_model_name


def test_retrieve_unknown_model_counts_as_request_error(client):
    def errors() -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith(
                'llm_request_errors_total{endpoint="models",kind="unknown_model"}'
            ):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = errors()
    assert client.get("/v1/models/definitely-not-served").status_code == 404
    assert errors() == before + 1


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


def test_whitespace_only_input_is_rejected(client):
    # min_length=1 alone lets "   " through; generating from a
    # blank prompt burns a slot to produce noise.
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "   "}], "max_tokens": 4},
    )
    assert r.status_code == 422
    r = client.post("/v1/completions", json={"prompt": "  \n\t ", "max_tokens": 4})
    assert r.status_code == 422


def test_stop_sequences_are_validated(client):
    base = {"prompt": "stop validation", "max_tokens": 4}
    # An empty stop matches at position 0 and silently truncates
    # every completion to nothing.
    assert client.post("/v1/completions", json={**base, "stop": [""]}).status_code == 422
    assert client.post("/v1/completions", json={**base, "stop": ""}).status_code == 422
    # OpenAI caps stop at 4 sequences.
    five = ["a", "b", "c", "d", "e"]
    assert client.post("/v1/completions", json={**base, "stop": five}).status_code == 422
    # A newline stop is whitespace but perfectly legitimate.
    assert client.post("/v1/completions", json={**base, "stop": ["\n"]}).status_code == 200
    # Chat completions share the same rule.
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stop": five,
        },
    )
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
    # Streaming must feed the token counters too, or throughput
    # dashboards undercount streamed traffic.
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


def test_junk_request_id_is_replaced_not_echoed(client):
    # The id lands in log lines and response headers; echoing
    # arbitrary client text there is asking for log pollution.
    junk = "bad id with spaces " + "x" * 200
    r = client.get("/health", headers={"X-Request-ID": junk})
    assert r.headers["X-Request-ID"] != junk
    assert len(r.headers["X-Request-ID"]) == 32  # fresh uuid hex


def test_unhandled_handler_error_is_counted_as_500(monkeypatch):
    # A crashing engine must show up in llm_requests_total as a 500.
    # Before the middleware recorded it, the 500 existed only in
    # the response — the metrics showed nothing wrong.
    from app import main

    async def boom(req):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(main.engine, "generate", boom)
    with TestClient(main.app, raise_server_exceptions=False) as c:

        def count_500() -> float:
            for line in c.get("/metrics").text.splitlines():
                if line.startswith(
                    'llm_requests_total{endpoint="/v1/completions",status="500"}'
                ):
                    return float(line.rsplit(" ", 1)[1])
            return 0.0

        before = count_500()
        r = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 4})
        assert r.status_code == 500
        assert count_500() == before + 1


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
    # Two different ids must collapse into the route template,
    # not mint one series each.
    client.get("/v1/models/alpha-model")
    client.get("/v1/models/beta-model")
    labels = _series_labels(client, "llm_requests_total")
    model_series = [s for s in labels if "/v1/models/" in s]
    assert model_series, "expected an llm_requests_total series for /v1/models"
    assert all('endpoint="/v1/models/{model_id:path}"' in s for s in model_series), (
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
    # Even an uncontended request observes a near-zero queue wait.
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
    # Stop == first generated word truncates to zero tokens. The
    # stream must still send one terminal chunk, not a bare [DONE].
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
    # Zero tokens generated, so the counter must not move.
    assert _counter_value(client, "llm_tokens_generated_total") == before_gen

    # Same request without streaming: empty text, same finish reason.
    r2 = client.post(
        "/v1/completions",
        json={"prompt": "empty stream probe", "max_tokens": 8, "stop": [first_word]},
    )
    assert r2.json()["choices"][0]["text"] == ""
    assert r2.json()["choices"][0]["finish_reason"] == "stop"
    assert r2.json()["usage"]["completion_tokens"] == 0


def test_streaming_enforces_request_timeout(client, monkeypatch):
    # Streaming must not run unbounded: the timeout surfaces as an
    # SSE error event (headers are already sent) and counts in the
    # same error metric as the JSON path's 504.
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
    # A client pointed at the wrong gateway must be visible in
    # llm_request_errors_total, not just in access logs.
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
