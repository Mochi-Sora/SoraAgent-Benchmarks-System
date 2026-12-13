from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from sora_bench.adapters import (
    AdapterResult,
    HttpAdapter,
    resolve_http_settings,
)
from sora_bench.cli import main
from sora_bench.config import BenchConfig
from sora_bench.scenarios import TaskScenario


class _FakeResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        if isinstance(payload, bytes):
            self._body = payload
        else:
            self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _scenario() -> TaskScenario:
    return TaskScenario(
        id="general/http",
        suite="general",
        task="What is 2 + 2?",
        expected_answer_terms=["4"],
    )


def test_http_adapter_posts_an_openai_chat_request(monkeypatch):
    captured: dict = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()
        }
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "choices": [{"message": {"content": "4"}}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            }
        )

    monkeypatch.setattr("sora_bench.adapters.urlopen", fake_urlopen)
    adapter = HttpAdapter(
        provider="openai",
        base_url="https://example.test/v1",
        model="test-model",
        api_key="secret",
        timeout=9.0,
        temperature=0.2,
    )
    result = adapter.run(_scenario())

    assert result.error == ""
    assert result.answer == "4"
    assert result.prompt_tokens == 11
    assert result.completion_tokens == 2
    assert result.total_tokens == 13
    assert result.reported_cached_tokens == 3
    assert result.metadata["adapter"] == "http"
    assert result.metadata["provider"] == "openai"
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["timeout"] == 9.0
    assert captured["headers"]["authorization"] == "Bearer secret"
    body = captured["body"]
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.2
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1] == {
        "role": "user",
        "content": "What is 2 + 2?",
    }


def test_http_adapter_parses_content_parts_and_tool_calls(monkeypatch):
    def fake_urlopen(_request, timeout):
        return _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "hello "},
                                {"type": "text", "text": "world"},
                            ],
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"id": 7}',
                                    }
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("sora_bench.adapters.urlopen", fake_urlopen)
    result = HttpAdapter(
        base_url="https://example.test/v1", model="test-model"
    ).run(_scenario())
    assert result.error == ""
    assert result.answer == "hello \nworld"
    assert result.tool_calls == [{"name": "lookup", "arguments": {"id": 7}}]


def test_http_adapter_reports_http_errors_without_leaking_the_key(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "rate limited",
            Message(),
            io.BytesIO(b'{"error":"quota exceeded"}'),
        )

    monkeypatch.setattr("sora_bench.adapters.urlopen", fake_urlopen)
    result = HttpAdapter(
        base_url="https://example.test/v1",
        model="test-model",
        api_key="super-secret",
    ).run(_scenario())
    assert "HTTP 429" in result.error
    assert "quota exceeded" in result.error
    assert "super-secret" not in result.error


def test_http_adapter_rejects_invalid_json_and_empty_answers(monkeypatch):
    monkeypatch.setattr(
        "sora_bench.adapters.urlopen",
        lambda request, timeout: _FakeResponse(b"not json"),
    )
    adapter = HttpAdapter(base_url="https://example.test/v1", model="test-model")
    assert "not a JSON object" in adapter.run(_scenario()).error

    monkeypatch.setattr(
        "sora_bench.adapters.urlopen",
        lambda request, timeout: _FakeResponse({"choices": []}),
    )
    assert "no non-empty answer" in adapter.run(_scenario()).error


def test_http_metadata_redacts_url_credentials(monkeypatch):
    monkeypatch.setattr(
        "sora_bench.adapters.urlopen",
        lambda request, timeout: _FakeResponse(
            {"choices": [{"message": {"content": "ok"}}]}
        ),
    )
    result = HttpAdapter(
        base_url="https://user:pass@example.test/v1", model="test-model"
    ).run(_scenario())
    endpoint = result.metadata["endpoint"]
    assert endpoint == "https://example.test/v1/chat/completions"
    assert "user" not in endpoint
    assert "pass" not in endpoint


def test_http_adapter_reports_network_errors(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("sora_bench.adapters.urlopen", fake_urlopen)
    result = HttpAdapter(
        base_url="https://example.test/v1", model="test-model"
    ).run(_scenario())
    assert "URLError" in result.error
    assert "connection refused" in result.error


def test_http_config_switches_to_live_and_requires_a_model():
    with pytest.raises(ValueError, match="--model"):
        BenchConfig(adapter="http", suites=("general",))

    config = BenchConfig(adapter="http", model="test-model", suites=("general",))
    assert config.mode == "live"
    assert config.provider_kind == "openai"


def test_resolve_http_settings_reads_provider_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    settings = resolve_http_settings("deepseek")
    assert settings["base_url"] == "https://api.deepseek.com"
    assert settings["model"] == "deepseek-chat"
    assert settings["api_key"] == "deepseek-key"


def test_cli_http_adapter_writes_an_external_report(tmp_path: Path, monkeypatch):
    def fake_run(self, scenario):
        return AdapterResult(
            answer="mock answer",
            prompt_tokens=3,
            completion_tokens=1,
            latency_ms=1.0,
            metadata={"adapter": "http"},
        )

    monkeypatch.setattr("sora_bench.adapters.HttpAdapter.run", fake_run)
    output = tmp_path / "http"
    code = main(
        [
            "--adapter",
            "http",
            "--model",
            "test-model",
            "--suites",
            "general",
            "--out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert report["adapter"] == "http"
    assert report["provider"] == "external-http"
    assert report["mode"] == "live"
    assert report["suites"]["general"]["run_count"] == 8
    assert report["runs"][0]["metadata"]["adapter"] == "http"


def test_cli_http_adapter_requires_a_model(tmp_path: Path):
    code = main(
        [
            "--adapter",
            "http",
            "--suites",
            "general",
            "--out",
            str(tmp_path / "missing-model"),
        ]
    )
    assert code == 2


def test_cli_http_custom_provider_requires_a_base_url(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SORA_BASE_URL", raising=False)
    code = main(
        [
            "--adapter",
            "http",
            "--provider",
            "custom",
            "--model",
            "test-model",
            "--suites",
            "general",
            "--out",
            str(tmp_path / "missing-url"),
        ]
    )
    assert code == 2
