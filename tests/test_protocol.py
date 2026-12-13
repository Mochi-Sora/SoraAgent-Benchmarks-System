from __future__ import annotations

from pathlib import Path

from sora_bench.config import BenchConfig
from sora_bench.harness import BenchmarkHarness
from sora_bench.suites import run_suite


def test_protocol_suite_passes_every_check(tmp_path: Path):
    config = BenchConfig(
        suites=("protocol",),
        runs=1,
        output_dir=tmp_path / "protocol",
    )
    harness = BenchmarkHarness(config)
    try:
        suite = run_suite(harness, "protocol")
    finally:
        harness.close()

    assert suite.error == ""
    assert suite.score == 100.0
    metrics = {item.key: item for item in suite.metrics}
    assert metrics["protocol_conformance_rate"].value == 100.0
    assert metrics["protocol_handshake_score"].value == 100.0
    assert metrics["protocol_envelope_score"].value == 100.0
    assert metrics["protocol_auth_score"].value == 100.0
    assert metrics["protocol_events_score"].value == 100.0
    assert metrics["protocol_plugins_score"].value == 100.0
    assert metrics["protocol_limits_score"].value == 100.0
    assert suite.diagnostics["checks_total"] == 10
    assert suite.diagnostics["checks_passed"] == 10
    assert suite.diagnostics["checks_failed"] == 0
    assert len(suite.diagnostics["checks"]) == 10
    assert all(item["ok"] for item in suite.diagnostics["checks"])


def test_protocol_gate_is_critical(tmp_path: Path):
    from sora_bench.gates import GATES

    gate = next(item for item in GATES if item.id == "conformance/protocol")
    assert gate.severity == "critical"
    assert gate.metric == "protocol_conformance_rate"
    assert gate.comparator == "min"
    assert gate.threshold == 100.0
