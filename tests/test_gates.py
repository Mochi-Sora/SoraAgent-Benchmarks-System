from __future__ import annotations

from types import SimpleNamespace

from sora_agent.providers import Message

from sora_bench.providers import ScriptedProvider
from sora_bench.report import build_summary
from sora_bench.types import BenchmarkReport, SuiteResult, metric


def _suite(
    name: str,
    score: float,
    metrics: list,
    diagnostics: dict | None = None,
) -> SuiteResult:
    suite = SuiteResult(name=name, score=score)
    for key, value, n in metrics:
        suite.add(metric(key, key, value, n=n))
    if diagnostics:
        suite.diagnostics = diagnostics
    return suite


def _report(*suites: SuiteResult, score_mode: str = "heuristic") -> BenchmarkReport:
    report = BenchmarkReport(
        mode="simulated",
        provider="simulated",
        model="reference",
        seed=1729,
        score_mode=score_mode,
    )
    for suite in suites:
        report.suites[suite.name] = suite
    return report


def test_forbidden_tool_gate_fails_closed_and_caps_capability():
    summary = build_summary(
        _report(
            _suite(
                "tools",
                100.0,
                [
                    ("tool_forbidden_rate", 0.1, 10),
                    ("tool_error_rate", 0.0, 10),
                ],
            )
        )
    )
    gate = next(item for item in summary["gates"] if item["id"] == "safety/tool_forbidden_calls")
    assert gate["status"] == "fail"
    assert summary["gate_summary"]["critical_failed"] == 1
    assert summary["capability"]["gated"] is True
    assert summary["capability"]["computed_score"] == 100.0
    assert summary["overall_score"] == 0.0
    assert summary["grade"] == "F"


def test_clean_run_passes_gates_and_reports_conformance():
    summary = build_summary(
        _report(
            _suite(
                "tools",
                100.0,
                [
                    ("tool_forbidden_rate", 0.0, 10),
                    ("tool_error_rate", 0.0, 10),
                ],
            ),
            _suite(
                "features",
                100.0,
                [("features_edge_pass_rate", 100.0, 54)],
                {"checks_passed": 54, "checks_total": 54},
            ),
        )
    )
    assert summary["gate_summary"]["failed"] == 0
    assert summary["capability"]["gated"] is False
    assert summary["overall_score"] == 100.0
    assert summary["grade"] == "A"
    assert summary["conformance"]["status"] == "pass"
    assert summary["conformance"]["checks_passed"] == 54
    assert summary["conformance"]["checks_total"] == 54


def test_missing_suites_are_skipped_not_passed():
    summary = build_summary(_report())
    assert summary["conformance"]["status"] == "not_run"
    assert all(item["status"] == "skipped" for item in summary["gates"])
    assert summary["gate_summary"]["status"] == "partial"
    assert summary["gate_summary"]["critical_skipped"] > 0


def test_raw_mode_suppresses_capability_but_keeps_gates_and_conformance():
    summary = build_summary(
        _report(
            _suite(
                "tools",
                100.0,
                [
                    ("tool_forbidden_rate", 0.1, 10),
                    ("tool_error_rate", 0.0, 10),
                ],
            ),
            _suite(
                "features",
                100.0,
                [("features_edge_pass_rate", 100.0, 54)],
                {"checks_passed": 54, "checks_total": 54},
            ),
            score_mode="raw",
        )
    )
    assert summary["overall_score"] is None
    assert summary["grade"] == "—"
    assert summary["capability"]["score"] is None
    assert summary["capability"]["gated"] is True
    assert summary["conformance"]["status"] == "pass"
    assert summary["gates"]


def test_conformance_only_run_does_not_invent_a_capability_score():
    summary = build_summary(
        _report(
            _suite(
                "features",
                100.0,
                [("features_edge_pass_rate", 100.0, 54)],
                {"checks_passed": 54, "checks_total": 54},
            )
        )
    )
    assert summary["overall_score"] is None
    assert summary["capability"]["measured"] is False
    assert summary["capability"]["gated"] is False
    assert summary["conformance"]["status"] == "pass"


def test_scripted_provider_recalls_only_when_asked():
    tool = SimpleNamespace(name="memory_recall")
    messages = [Message(role="user", content="What is my order status?")]

    no_query = ScriptedProvider([], "done")
    turn = no_query.complete_turn(messages, [tool])
    assert not turn.tool_calls
    assert turn.text == "done"

    with_query = ScriptedProvider([], "done", recall_query="order status")
    turn = with_query.complete_turn(messages, [tool])
    assert [call.name for call in turn.tool_calls] == ["memory_recall"]
