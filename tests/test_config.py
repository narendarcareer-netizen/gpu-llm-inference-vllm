"""Settings parsing + validation tests.

Config is the gateway's contract with its deployment environment:
a typo'd env var must fail fast at startup (validate) or fall back
loudly to a sane default (from_env junk handling), never silently
serve with a broken timeout or port.
"""
import pytest

from app.config import Settings


def test_defaults_are_valid():
    assert Settings().validate() == []


def test_from_env_parses_typed_values(monkeypatch):
    monkeypatch.setenv("ENGINE", "MOCK")  # case-insensitive
    monkeypatch.setenv("MAX_MODEL_LEN", "16384")
    monkeypatch.setenv("GPU_MEMORY_UTILIZATION", "0.85")
    monkeypatch.setenv("ENABLE_PREFIX_CACHING", "false")
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "30.5")
    s = Settings.from_env()
    assert s.engine == "mock"
    assert s.max_model_len == 16384
    assert s.gpu_memory_utilization == 0.85
    assert s.enable_prefix_caching is False
    assert s.port == 9000
    assert s.request_timeout_seconds == 30.5
    assert s.validate() == []


def test_from_env_junk_falls_back_to_defaults(monkeypatch):
    monkeypatch.setenv("MAX_MODEL_LEN", "not-a-number")
    monkeypatch.setenv("GPU_MEMORY_UTILIZATION", "lots")
    monkeypatch.setenv("PORT", "eight-thousand")
    s = Settings.from_env()
    assert s.max_model_len == Settings.max_model_len
    assert s.gpu_memory_utilization == Settings.gpu_memory_utilization
    assert s.port == Settings.port


def test_from_env_bool_spellings(monkeypatch):
    for raw, expected in [("1", True), ("yes", True), ("on", True),
                          ("0", False), ("no", False), ("off", False)]:
        monkeypatch.setenv("ENABLE_PREFIX_CACHING", raw)
        assert Settings.from_env().enable_prefix_caching is expected


def test_validate_rejects_bad_engine():
    assert Settings(engine="tpu").validate()


def test_validate_rejects_nonpositive_timeout():
    assert Settings(request_timeout_seconds=0).validate()
    assert Settings(request_timeout_seconds=-5).validate()


def test_validate_rejects_bad_port():
    assert Settings(port=0).validate()
    assert Settings(port=70000).validate()


def test_validate_rejects_negative_mock_delay():
    assert Settings(mock_token_delay_seconds=-0.1).validate()


def test_validate_rejects_bad_dtype():
    assert Settings(dtype="int8").validate()
    assert Settings(dtype="bfloat16").validate() == []


def test_from_env_normalizes_dtype_and_quantization_case(monkeypatch):
    # Operators write DTYPE=BFLOAT16 / QUANTIZATION=FP8; vLLM expects
    # lowercase. Case alone must not fail startup validation.
    monkeypatch.setenv("DTYPE", "BFLOAT16")
    monkeypatch.setenv("QUANTIZATION", "FP8")
    s = Settings.from_env()
    assert s.dtype == "bfloat16"
    assert s.quantization == "fp8"
    assert s.validate() == []


def test_validate_rejects_empty_model_identity():
    assert Settings(model_name="").validate()
    assert Settings(served_model_name="   ").validate()
    assert Settings(host="").validate()


def test_validate_rejects_gpu_memory_out_of_range():
    assert Settings(gpu_memory_utilization=1.5).validate()
    assert Settings(gpu_memory_utilization=0.05).validate()
