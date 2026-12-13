"""Adapters for agents that are not the built-in SoraAgent harness.

The benchmark's portable ``general`` suite can score any agent that can answer a
task. The command adapter keeps that contract intentionally small and language
agnostic: one JSON request on stdin, one JSON response on stdout. The HTTP
adapter scores an OpenAI-compatible chat-completions endpoint instead.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence
from urllib.request import Request, urlopen


class AdapterError(RuntimeError):
    """The external agent did not honor the benchmark protocol."""


@dataclass
class AdapterResult:
    answer: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reported_cached_tokens: int = 0
    latency_ms: float = 0.0
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    capabilities: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.completion_tokens)


class CommandAdapter:
    """Run an arbitrary agent command with a minimal JSON stdin/stdout contract.

    Request::

        {"schema_version": 2, "scenario_id": "...", "suite": "general",
         "family": "general", "task": "...", "requires_tools": false,
         "capabilities": [], "metadata": {"difficulty": 1, "tags": [],
         "verifier": "answer_terms"}}

    Response (one JSON object, or the last line of stdout)::

        {"answer": "...", "tool_calls": [], "usage": {
            "prompt_tokens": 0, "completion_tokens": 0,
            "cached_tokens": 0
        }, "latency_ms": 0, "capabilities": {"tools": true}}

    ``answer`` is required. The other fields are optional. This is deliberately
    smaller than SoraAgent's native trace format so other harnesses can adopt it
    without importing SoraAgent.
    """

    def __init__(self, command: str, *, timeout: float = 120.0) -> None:
        self.command = str(command or "").strip()
        if not self.command:
            raise ValueError("agent command must not be empty")
        self.timeout = max(1.0, float(timeout))

    def run(self, scenario: Any) -> AdapterResult:
        request = build_portable_request(scenario)
        started = time.perf_counter()
        try:
            process = subprocess.run(
                shlex.split(self.command),
                input=json.dumps(request, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return AdapterResult(error="{}: {}".format(type(exc).__name__, exc))
        latency_ms = (time.perf_counter() - started) * 1000.0
        if process.returncode != 0:
            detail = (process.stderr or process.stdout or "").strip()[-800:]
            return AdapterResult(
                error="agent command exited {}: {}".format(process.returncode, detail),
                latency_ms=latency_ms,
            )
        try:
            payload = _parse_response(process.stdout)
        except AdapterError as exc:
            return AdapterResult(
                error=str(exc),
                latency_ms=latency_ms,
                metadata={"adapter": "command", "command": self.command},
            )
        answer = str(payload.get("answer", "") or "")
        if not answer.strip():
            return AdapterResult(
                error="agent response has no non-empty answer",
                latency_ms=latency_ms,
            )
        usage = payload.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        declared = payload.get("capabilities") or {}
        capabilities: Dict[str, Any] = {}
        if isinstance(declared, dict):
            capabilities = dict(declared)
        elif isinstance(declared, list):
            capabilities = {
                str(item): True for item in declared if isinstance(item, str)
            }
        return AdapterResult(
            answer=answer,
            tool_calls=[
                dict(item) for item in (payload.get("tool_calls") or []) if isinstance(item, dict)
            ][:100],
            prompt_tokens=max(0, int(usage.get("prompt_tokens", 0) or 0)),
            completion_tokens=max(0, int(usage.get("completion_tokens", 0) or 0)),
            reported_cached_tokens=max(0, int(usage.get("cached_tokens", 0) or 0)),
            latency_ms=float(payload.get("latency_ms") or latency_ms),
            capabilities=capabilities,
            metadata={
                "adapter": "command",
                "command": self.command,
                "reported_usage": bool(usage),
                "declared_capabilities": capabilities,
            },
        )


def _parse_response(stdout: str) -> Dict[str, Any]:
    text = str(stdout or "").strip()
    if not text:
        raise AdapterError("agent produced no stdout")
    candidates: Sequence[str] = (text, text.splitlines()[-1].strip())
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise AdapterError("agent response is not a JSON object")


def build_portable_request(scenario: Any) -> Dict[str, Any]:
    """The schema-v2 request shared by every portable adapter."""

    suite = str(getattr(scenario, "suite", "") or "")
    scenario_capabilities = [
        str(item) for item in (getattr(scenario, "capabilities", []) or [])
    ]
    expected_calls = getattr(scenario, "expected_calls", []) or []
    return {
        "schema_version": 2,
        "scenario_id": str(getattr(scenario, "id", "")),
        "suite": suite,
        "family": str(getattr(scenario, "family", "") or suite),
        "task": str(getattr(scenario, "task", "")),
        "requires_tools": bool(expected_calls or "tools" in scenario_capabilities),
        "capabilities": scenario_capabilities,
        "metadata": {
            "difficulty": int(getattr(scenario, "difficulty", 1) or 1),
            "tags": [str(item) for item in (getattr(scenario, "tags", []) or [])],
            "verifier": str(getattr(scenario, "verifier", "") or ""),
        },
    }


def build_external_adapter(config: Any) -> Any:
    """Build ``CommandAdapter`` or ``HttpAdapter`` from a config object."""

    kind = str(getattr(config, "adapter", "command") or "command").strip().lower()
    timeout = float(getattr(config, "timeout", 60.0) or 60.0)
    if kind == "http":
        return HttpAdapter(
            provider=str(getattr(config, "provider_kind", "openai") or "openai"),
            base_url=str(getattr(config, "base_url", "") or ""),
            model=str(getattr(config, "model", "") or ""),
            api_key=str(getattr(config, "api_key", "") or ""),
            timeout=timeout,
            temperature=float(getattr(config, "temperature", 0.0) or 0.0),
        )
    return CommandAdapter(
        str(getattr(config, "agent_command", "") or ""), timeout=timeout
    )


DEFAULT_HTTP_SYSTEM_PROMPT = (
    "You are a helpful assistant being evaluated by a benchmark. "
    "Answer the user's task directly and concisely in plain text. "
    "Do not call tools and do not ask clarifying questions."
)


class HttpAdapter:
    """Score an OpenAI-compatible chat-completions endpoint on the general suite.

    The adapter sends one system message and the task as a user message, then
    reads ``choices[0].message.content`` and ``usage``. It uses only the standard
    library, so the portable benchmark needs no extra dependency.
    """

    def __init__(
        self,
        *,
        provider: str = "openai",
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout: float = 60.0,
        temperature: float = 0.0,
        system_prompt: str = DEFAULT_HTTP_SYSTEM_PROMPT,
    ) -> None:
        settings = resolve_http_settings(
            provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        self.provider = settings["provider"]
        self.model = settings["model"]
        self.api_key = settings["api_key"]
        self.endpoint = _chat_completions_url(settings["base_url"])
        self.timeout = max(1.0, float(timeout))
        self.temperature = max(0.0, min(2.0, float(temperature)))
        self.system_prompt = str(system_prompt or "").strip()

    def run(self, scenario: Any) -> AdapterResult:
        request = build_portable_request(scenario)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": request["task"]},
            ],
            "temperature": self.temperature,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "sora-agent-benchmark-http",
        }
        if self.api_key:
            headers["Authorization"] = "Bearer {}".format(self.api_key)
        http_request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        status = 0
        try:
            with urlopen(http_request, timeout=self.timeout) as response:
                status = int(getattr(response, "status", 200) or 200)
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            try:
                detail = _error_body(exc)
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001 - closing an error body is best effort
                    pass
            return AdapterResult(
                error="HTTP {} from {}: {}".format(
                    exc.code, _redact_url(self.endpoint), detail
                ),
                latency_ms=latency_ms,
                metadata=self._metadata(status=exc.code),
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return AdapterResult(
                error="{}: {}".format(type(exc).__name__, exc),
                latency_ms=latency_ms,
                metadata=self._metadata(status=0),
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            body = json.loads(raw)
        except ValueError:
            return AdapterResult(
                error="HTTP response is not a JSON object",
                latency_ms=latency_ms,
                metadata=self._metadata(status=status),
            )
        if not isinstance(body, dict):
            return AdapterResult(
                error="HTTP response is not a JSON object",
                latency_ms=latency_ms,
                metadata=self._metadata(status=status),
            )
        choices = body.get("choices")
        message: Dict[str, Any] = {}
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            candidate = choices[0].get("message")
            if isinstance(candidate, dict):
                message = candidate
        answer = _content_text(message.get("content"))
        if not answer.strip():
            return AdapterResult(
                error="HTTP response has no non-empty answer",
                latency_ms=latency_ms,
                metadata=self._metadata(status=status),
            )
        usage = body.get("usage")
        usage_map = usage if isinstance(usage, dict) else {}
        tool_calls = _http_tool_calls(message.get("tool_calls"))
        return AdapterResult(
            answer=answer,
            tool_calls=tool_calls,
            prompt_tokens=_usage_int(usage_map, "prompt_tokens"),
            completion_tokens=_usage_int(usage_map, "completion_tokens"),
            reported_cached_tokens=_cached_tokens(usage_map),
            latency_ms=latency_ms,
            metadata={
                **self._metadata(status=status),
                "reported_usage": bool(usage_map),
                "tool_calls": len(tool_calls),
            },
        )

    def _metadata(self, *, status: int) -> Dict[str, Any]:
        return {
            "adapter": "http",
            "provider": self.provider,
            "model": self.model,
            "endpoint": _redact_url(self.endpoint),
            "status": int(status),
        }


def resolve_http_settings(
    provider: str = "openai",
    *,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
) -> Dict[str, str]:
    """Resolve provider environment defaults for the HTTP adapter."""

    kind = (provider or "openai").strip().lower()
    if kind in {"openai", "azure"}:
        model_env, model_default = "OPENAI_MODEL", "gpt-5.4-mini"
        key_env = "OPENAI_API_KEY"
        url_env, url_default = "OPENAI_BASE_URL", "https://api.openai.com/v1"
    elif kind in {"deepseek", "ds"}:
        model_env, model_default = "DEEPSEEK_MODEL", "deepseek-flash"
        key_env = "DEEPSEEK_API_KEY"
        url_env, url_default = "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
    elif kind in {"qwen", "dashscope"}:
        model_env, model_default = "QWEN_MODEL", "qwen3.7-plus"
        key_env = "DASHSCOPE_API_KEY"
        url_env = "QWEN_BASE_URL"
        url_default = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    elif kind in {"custom", "openai-compatible", "http"}:
        model_env, model_default = "SORA_CUSTOM_MODEL", "gpt-5.4-mini"
        key_env = "SORA_CUSTOM_API_KEY"
        url_env, url_default = "SORA_BASE_URL", ""
        if not (base_url or os.getenv(url_env)):
            raise ValueError(
                "HTTP adapter custom provider requires --base-url or SORA_BASE_URL"
            )
    else:
        raise ValueError("unknown HTTP provider kind: {}".format(provider))

    resolved_model = (model or os.getenv(model_env, model_default)).strip()
    if not resolved_model:
        raise ValueError("HTTP adapter requires --model")
    resolved_url = (base_url or os.getenv(url_env, "") or url_default).strip()
    if not resolved_url:
        raise ValueError("HTTP adapter requires a base URL")
    return {
        "provider": kind,
        "base_url": resolved_url,
        "model": resolved_model,
        "api_key": (api_key or os.getenv(key_env, "")).strip(),
    }


def _chat_completions_url(base_url: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("HTTP adapter requires a base URL")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _redact_url(url: str) -> str:
    parts = urllib.parse.urlsplit(str(url or ""))
    netloc = parts.hostname or ""
    if ":" in netloc and not netloc.startswith("["):
        netloc = "[{}]".format(netloc)
    if parts.port:
        netloc = "{}:{}".format(netloc, parts.port)
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _http_tool_calls(raw: Any) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "")
        if not name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                decoded = json.loads(arguments)
            except ValueError:
                decoded = {"raw": arguments}
            arguments = decoded
        calls.append(
            {
                "name": name,
                "arguments": arguments if isinstance(arguments, dict) else {},
            }
        )
    return calls[:100]


def _usage_int(usage: Dict[str, Any], key: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _cached_tokens(usage: Dict[str, Any]) -> int:
    cached = 0
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    if isinstance(details, dict):
        cached = max(cached, _usage_int(details, "cached_tokens"))
    for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens"):
        cached = max(cached, _usage_int(usage, key))
    return cached


def _error_body(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read().decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001 - reading an error body is best effort
        body = str(getattr(error, "reason", "") or "")
    return body[-800:]
