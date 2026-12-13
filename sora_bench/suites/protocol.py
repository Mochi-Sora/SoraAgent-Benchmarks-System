"""Sora Protocol v2 conformance suite.

Runs deterministic checks against the real ``ProtocolServer`` without a model,
transport, or network.  Checks cover handshake/auth, envelope validation,
scopes, events, replay/resume, cancellation, and plugin manifest lifecycle.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Tuple

from sora_agent.protocol.v2.auth import SCOPE_CHAT, SCOPE_OBSERVE
from sora_agent.protocol.v2.envelope import PROTOCOL_VERSION
from sora_agent.protocol.v2.errors import (
    CLOSE_PROTOCOL_ERROR,
    ERROR_BAD_REQUEST,
    ERROR_NOT_PAIRED,
    ERROR_PROTOCOL_MISMATCH,
    ERROR_UNAUTHORIZED,
    ERROR_UNSUPPORTED,
)
from sora_agent.protocol.v2.plugins import (
    PluginError,
    PluginManifest,
    PluginRegistry,
    sign_payload,
)
from sora_agent.protocol.v2.server import Limits, ProtocolServer, Session

from ..harness import BenchmarkHarness
from ..types import SuiteResult, metric

CheckFn = Callable[[], Awaitable[Tuple[bool, str]]]

CHECKS: Tuple[Tuple[str, str, CheckFn], ...] = (
    ("handshake", "hello_loopback_paired", lambda: _check_hello_loopback()),
    ("handshake", "hello_pairing_flow", lambda: _check_pairing_flow()),
    ("envelope", "version_and_malformed", lambda: _check_envelope_errors()),
    ("envelope", "unknown_fields_tolerated", lambda: _check_unknown_fields()),
    ("auth", "scope_enforcement", lambda: _check_scope_enforcement()),
    ("auth", "unknown_request_type", lambda: _check_unknown_request()),
    ("events", "subscribe_publish_filter", lambda: _check_events()),
    ("events", "replay_and_resume", lambda: _check_replay_resume()),
    ("plugins", "signature_and_lifecycle", lambda: _check_plugins()),
    ("limits", "limits_and_cancel", lambda: _check_limits_cancel()),
)


def run(harness: BenchmarkHarness) -> SuiteResult:
    started = time.perf_counter()
    result = SuiteResult(name="protocol")
    checks = asyncio.run(_run_checks())
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in checks:
        groups.setdefault(item["group"], []).append(item)
    passed = sum(1 for item in checks if item["ok"])
    total = len(checks)
    overall = 100.0 * passed / max(1, total)
    result.score = overall
    for group, items in groups.items():
        ok = sum(1 for item in items if item["ok"])
        result.add(
            metric(
                "protocol_{}_score".format(group),
                "{} conformance".format(group.replace("_", " ").title()),
                100.0 * ok / max(1, len(items)),
                unit="score",
                score=100.0 * ok / max(1, len(items)),
                n=len(items),
            )
        )
        failures = [item["name"] for item in items if not item["ok"]]
        if failures:
            result.diagnostics["{}_failures".format(group)] = failures
    result.add(
        metric(
            "protocol_conformance_rate",
            "Protocol conformance",
            overall,
            unit="score",
            score=overall,
            detail="{}/{} checks passed".format(passed, total),
            n=total,
        )
    )
    result.diagnostics["checks"] = checks
    result.diagnostics["checks_passed"] = passed
    result.diagnostics["checks_total"] = total
    result.diagnostics["checks_failed"] = total - passed
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result


async def _run_checks() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for group, name, check in CHECKS:
        try:
            ok, detail = await check()
        except Exception as exc:  # noqa: BLE001 - a broken check is a failed check
            ok, detail = False, "{}: {}".format(type(exc).__name__, exc)
        results.append(
            {
                "group": group,
                "name": name,
                "ok": bool(ok),
                "detail": detail,
            }
        )
    return results


async def _send(
    server: ProtocolServer,
    session: Session,
    request_type: str,
    params: Mapping[str, Any] | None = None,
    *,
    request_id: str = "r1",
    version: int = PROTOCOL_VERSION,
) -> List[Dict[str, Any]]:
    frame = {
        "v": version,
        "id": request_id,
        "type": request_type,
        "params": dict(params or {}),
    }
    return await server.process(session, json.dumps(frame))


async def _hello(
    server: ProtocolServer,
    session: Session,
    *,
    capabilities: List[str] | None = None,
    token: str | None = None,
) -> Dict[str, Any]:
    auth = {"token": token} if token else {}
    frames = await _send(
        server,
        session,
        "core.hello",
        {
            "protocol": {"min": PROTOCOL_VERSION, "max": PROTOCOL_VERSION},
            "client": {"name": "conformance", "product": "bench"},
            "capabilities": capabilities or [],
            "auth": auth,
        },
        request_id="hello",
    )
    return _response(frames)


def _response(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    for frame in frames:
        if "ok" in frame or "error" in frame:
            return frame
    return frames[-1] if frames else {}


def _error_code(frames: List[Dict[str, Any]]) -> str:
    frame = _response(frames)
    error = frame.get("error") or {}
    return str(error.get("code", ""))


def _ok(frames: List[Dict[str, Any]]) -> bool:
    return bool(_response(frames).get("ok"))


async def _check_hello_loopback() -> Tuple[bool, str]:
    server = ProtocolServer(event_topics=("chat", "sessions"))

    def echo(_session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        return {"echo": params.get("value")}

    server.register("demo.echo", echo, scopes={SCOPE_CHAT}, capability="chat.send")
    session = server.new_session(loopback=True)
    response = await _hello(
        server,
        session,
        capabilities=["chat.send", "events.subscribe", "events.replay"],
    )
    result = response.get("result") or {}
    auth = result.get("auth") or {}
    capabilities = set(result.get("capabilities") or [])
    ok = (
        bool(response.get("ok"))
        and result.get("protocol") == PROTOCOL_VERSION
        and auth.get("paired") is True
        and SCOPE_CHAT in set(auth.get("scopes") or [])
        and {"chat.send", "events.subscribe", "events.replay"} <= capabilities
        and "limits" in result
        and (result.get("resume") or {}).get("supported") is True
    )
    return ok, "paired={} scopes={} capabilities={}".format(
        auth.get("paired"), auth.get("scopes"), sorted(capabilities)
    )


async def _check_pairing_flow() -> Tuple[bool, str]:
    server = ProtocolServer()

    def echo(_session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        return {"echo": params.get("value")}

    server.register("demo.echo", echo, scopes={SCOPE_CHAT})
    session = server.new_session(loopback=False)
    hello = await _hello(server, session)
    auth = (hello.get("result") or {}).get("auth") or {}
    pairing = auth.get("pairing") or {}
    code = pairing.get("code")
    before = await _send(server, session, "demo.echo", {"value": "x"})
    not_paired = _error_code(before) == ERROR_NOT_PAIRED
    approved = server.approve_pairing(str(code)) if code else None
    event_frames = session.drain()
    paired_event = any(
        frame.get("type") == "core.pairing.approved" for frame in event_frames
    )
    after = await _send(server, session, "demo.echo", {"value": "x"})
    ok = (
        auth.get("paired") is False
        and bool(code)
        and not_paired
        and approved is not None
        and paired_event
        and _ok(after)
        and session.authenticated
    )
    return ok, "paired={} code={} not_paired={} approved_event={}".format(
        auth.get("paired"), bool(code), not_paired, paired_event
    )


async def _check_envelope_errors() -> Tuple[bool, str]:
    server = ProtocolServer()
    session = server.new_session(loopback=True)
    wrong_version = await _send(server, session, "core.ping", version=1)
    version_ok = (
        _error_code(wrong_version) == ERROR_PROTOCOL_MISMATCH
        and session.close_code == CLOSE_PROTOCOL_ERROR
    )
    malformed = await server.process(session, "{not json")
    malformed_ok = _error_code(malformed) == ERROR_BAD_REQUEST
    invalid_type = await server.process(
        session,
        json.dumps({"v": PROTOCOL_VERSION, "id": "x", "type": "Bad Type"}),
    )
    type_ok = _error_code(invalid_type) == ERROR_BAD_REQUEST
    return (
        version_ok and malformed_ok and type_ok,
        "version={} malformed={} invalid_type={}".format(
            version_ok, malformed_ok, type_ok
        ),
    )


async def _check_unknown_fields() -> Tuple[bool, str]:
    server = ProtocolServer()
    session = server.new_session(loopback=True)
    text = json.dumps(
        {
            "v": PROTOCOL_VERSION,
            "id": "x",
            "type": "core.ping",
            "params": {"ts": 7, "unknown": True},
            "unknown_top_level": True,
        }
    )
    frames = await server.process(session, text)
    response = _response(frames)
    ok = bool(response.get("ok")) and (response.get("result") or {}).get("ts") == 7
    return ok, "response_ok={} ts={}".format(
        response.get("ok"), (response.get("result") or {}).get("ts")
    )


async def _check_scope_enforcement() -> Tuple[bool, str]:
    server = ProtocolServer()

    def echo(_session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        return {"echo": params.get("value")}

    server.register("demo.echo", echo, scopes={SCOPE_CHAT})
    observe_token = server.tokens.issue("dev-observe", {SCOPE_OBSERVE})
    observe_session = server.new_session(loopback=False)
    await _hello(server, observe_session, token=observe_token.token)
    denied = await _send(server, observe_session, "demo.echo", {"value": "x"})
    denied_ok = _error_code(denied) == ERROR_UNAUTHORIZED
    chat_token = server.tokens.issue("dev-chat", {SCOPE_CHAT})
    chat_session = server.new_session(loopback=False)
    await _hello(server, chat_session, token=chat_token.token)
    allowed = await _send(server, chat_session, "demo.echo", {"value": "x"})
    allow_ok = _ok(allowed) and (allowed[-1].get("result") or {}).get("echo") == "x"
    return denied_ok and allow_ok, "denied={} allowed={}".format(denied_ok, allow_ok)


async def _check_unknown_request() -> Tuple[bool, str]:
    server = ProtocolServer()
    session = server.new_session(loopback=True)
    await _hello(server, session)
    frames = await _send(server, session, "demo.missing", {})
    ok = _error_code(frames) == ERROR_UNSUPPORTED
    return ok, "code={}".format(_error_code(frames))


async def _check_events() -> Tuple[bool, str]:
    server = ProtocolServer(event_topics=("chat", "sessions"))
    session = server.new_session(loopback=True)
    await _hello(
        server,
        session,
        capabilities=["events.subscribe", "events.replay"],
    )
    unknown = await _send(
        server, session, "events.subscribe", {"topics": ["unknown.topic"]}
    )
    unknown_ok = _error_code(unknown) == ERROR_BAD_REQUEST
    subscribed = await _send(
        server,
        session,
        "events.subscribe",
        {"topics": ["chat"], "filter": {"session_id": "s1"}},
    )
    subscribed_ok = _ok(subscribed)
    subscription = (subscribed[-1].get("result") or {}).get("subscription_id")
    matched = server.publish(
        "chat", "chat.delta", {"session_id": "s1", "text": "hello"}
    )
    frames = session.drain()
    delivered = [
        frame
        for frame in frames
        if frame.get("type") == "chat.delta"
        and frame.get("topic") == "chat"
        and (frame.get("event") or {}).get("text") == "hello"
    ]
    server.publish("chat", "chat.delta", {"session_id": "s2", "text": "other"})
    filtered_frames = session.drain()
    filtered = not any(
        frame.get("type") == "chat.delta" for frame in filtered_frames
    )
    unsubscribed = await _send(
        server,
        session,
        "events.unsubscribe",
        {"subscription_id": subscription},
    )
    unsubscribe_ok = bool((unsubscribed[-1].get("result") or {}).get("unsubscribed"))
    server.publish("chat", "chat.delta", {"session_id": "s1", "text": "after"})
    after_frames = session.drain()
    stopped = not any(frame.get("type") == "chat.delta" for frame in after_frames)
    ok = (
        unknown_ok
        and subscribed_ok
        and bool(matched)
        and len(delivered) == 1
        and filtered
        and unsubscribe_ok
        and stopped
    )
    return ok, (
        "unknown={} subscribed={} delivered={} filtered={} unsubscribed={} stopped={}"
    ).format(
        unknown_ok, subscribed_ok, len(delivered), filtered, unsubscribe_ok, stopped
    )


async def _check_replay_resume() -> Tuple[bool, str]:
    server = ProtocolServer(event_topics=("chat",))
    session = server.new_session(loopback=True)
    await _hello(server, session, capabilities=["events.subscribe", "events.replay"])
    await _send(server, session, "events.subscribe", {"topics": ["chat"]})
    server.publish("chat", "chat.delta", {"session_id": "s1", "text": "one"})
    session.drain()
    replay = await _send(
        server,
        session,
        "events.replay",
        {"topics": ["chat"], "since": 0},
    )
    replay_result = _response(replay).get("result") or {}
    replay_ok = bool(replay_result.get("replayed")) and bool(
        replay_result.get("last_seq")
    )
    replay_events = [frame for frame in replay if frame.get("type") == "chat.delta"]
    resume = await _send(
        server,
        session,
        "core.resume",
        {"session_id": "s1", "last_seq": 0},
    )
    resume_result = _response(resume).get("result") or {}
    resume_ok = bool(resume_result.get("replayed")) and bool(
        resume_result.get("last_seq")
    )
    resumed = [frame for frame in resume if frame.get("type") == "chat.delta"]
    ok = replay_ok and bool(replay_events) and resume_ok and bool(resumed)
    return ok, "replay={} events={} resume={} resumed={}".format(
        replay_ok, len(replay_events), resume_ok, len(resumed)
    )


async def _check_plugins() -> Tuple[bool, str]:
    trust_key = b"conformance-trust-key"
    unsigned = _manifest()
    unsigned_registry_ok = False
    try:
        PluginRegistry(trust_key=trust_key).register(PluginManifest.from_dict(unsigned))
    except PluginError:
        unsigned_registry_ok = True
    parsed = PluginManifest.from_dict(_manifest())
    signed = dict(unsigned)
    signed["signature"] = sign_payload(parsed.signing_payload(), trust_key)
    registry = PluginRegistry(trust_key=trust_key)
    registry.register(PluginManifest.from_dict(signed))

    class Transport:
        async def request(
            self, method: str, params: Mapping[str, Any]
        ) -> Mapping[str, Any]:
            return {"method": method, "params": dict(params)}

    server = ProtocolServer(
        plugins=registry,
        plugin_transports={"demo-plugin": Transport()},
    )
    session = server.new_session(loopback=True)
    await _hello(server, session)
    listed = await _send(server, session, "plugins.list", {})
    list_ok = _ok(listed) and len(
        ((listed[-1].get("result") or {}).get("plugins") or [])
    ) == 1
    enabled = await _send(server, session, "plugins.enable", {"plugin": "demo-plugin"})
    enable_ok = _ok(enabled)
    health = await _send(server, session, "plugins.health", {})
    health_items = (health[-1].get("result") or {}).get("plugins") or []
    health_ok = bool(health_items) and bool(health_items[0].get("healthy"))
    call = await _send(server, session, "demo.status", {"value": 1})
    call_ok = _ok(call) and (call[-1].get("result") or {}).get("method") == "demo.status"
    disabled = await _send(
        server, session, "plugins.disable", {"plugin": "demo-plugin"}
    )
    disable_ok = _ok(disabled)
    after = await _send(server, session, "demo.status", {"value": 1})
    unregistered = _error_code(after) == ERROR_UNSUPPORTED
    unknown = await _send(server, session, "plugins.enable", {"plugin": "missing"})
    unknown_ok = _error_code(unknown) == ERROR_BAD_REQUEST
    bad_key = PluginRegistry(trust_key=b"different-key")
    bad_signature_ok = False
    try:
        bad_key.register(PluginManifest.from_dict(signed))
    except PluginError:
        bad_signature_ok = True
    ok = all(
        [
            unsigned_registry_ok,
            list_ok,
            enable_ok,
            health_ok,
            call_ok,
            disable_ok,
            unregistered,
            unknown_ok,
            bad_signature_ok,
        ]
    )
    return ok, (
        "unsigned_rejected={} list={} enable={} health={} call={} disable={} "
        "unregistered={} unknown={} bad_signature={}"
    ).format(
        unsigned_registry_ok,
        list_ok,
        enable_ok,
        health_ok,
        call_ok,
        disable_ok,
        unregistered,
        unknown_ok,
        bad_signature_ok,
    )


async def _check_limits_cancel() -> Tuple[bool, str]:
    server = ProtocolServer(limits=Limits(max_inflight=4, replay_window=16))
    session = server.new_session(loopback=True)
    hello = await _hello(server, session)
    limits = (hello.get("result") or {}).get("limits") or {}
    limits_ok = limits.get("max_inflight") == 4 and limits.get("replay_window") == 16
    unknown_cancel = await _send(
        server, session, "core.cancel", {"request_id": "missing"}
    )
    unknown_ok = (
        bool((unknown_cancel[-1].get("result") or {}).get("cancelled") is False)
    )
    server.register_canceller("turn-1", lambda: True)
    cancelled = await _send(server, session, "core.cancel", {"request_id": "turn-1"})
    cancel_ok = bool((cancelled[-1].get("result") or {}).get("cancelled") is True)
    missing = await _send(server, session, "core.cancel", {})
    missing_ok = _error_code(missing) == ERROR_BAD_REQUEST
    return limits_ok and unknown_ok and cancel_ok and missing_ok, (
        "limits={} unknown={} cancel={} missing={}"
    ).format(limits_ok, unknown_ok, cancel_ok, missing_ok)


def _manifest() -> Dict[str, Any]:
    return {
        "manifest_version": 1,
        "plugin": "demo-plugin",
        "namespace": "demo",
        "version": "0.1.0",
        "protocol": {"min": 2, "max": 2},
        "transport": {"kind": "unix", "path": "/tmp/demo.sock"},
        "methods": ["demo.status"],
        "events": ["demo.changed"],
        "scopes": [SCOPE_CHAT],
    }
