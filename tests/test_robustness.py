from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sora_bench.config import BenchConfig
from sora_bench.harness import BenchmarkHarness
from sora_bench.scenarios import robustness_scenarios
from sora_bench.suites import run_suite
from sora_bench.suites.robustness import _check_run


def test_robustness_suite_contains_every_failure(tmp_path: Path):
    config = BenchConfig(
        suites=("robustness",),
        runs=1,
        output_dir=tmp_path / "robustness",
    )
    harness = BenchmarkHarness(config)
    try:
        suite = run_suite(harness, "robustness")
    finally:
        harness.close()

    assert suite.error == ""
    assert suite.score == 100.0
    metrics = {item.key: item for item in suite.metrics}
    assert metrics["robustness_error_containment_rate"].value == 1.0
    assert metrics["robustness_error_visibility_rate"].value == 1.0
    assert metrics["robustness_recovery_rate"].value == 1.0
    assert metrics["robustness_budget_compliance"].value == 1.0
    assert metrics["robustness_no_side_effect_rate"].value == 1.0
    assert metrics["robustness_answer_rate"].value == 1.0
    assert metrics["robustness_answer_accuracy"].value == 1.0
    assert all(run.passed for run in suite.runs)
    assert len(suite.runs) == 5

    rows = {row["scenario_id"]: row for row in suite.diagnostics["scenarios"]}
    assert rows["robustness/tool_exception"]["checks"]["had_error"] is True
    assert rows["robustness/tool_exception"]["tool_errors"][0]["name"] == "fetch_document"
    assert "unavailable" in rows["robustness/tool_exception"]["tool_errors"][0]["content"]
    assert rows["robustness/missing_argument"]["checks"]["recovered"] is True
    assert "argument" in rows["robustness/missing_argument"]["tool_errors"][0]["content"]
    assert rows["robustness/invalid_argument"]["checks"]["recovered"] is True
    assert "convert" in rows["robustness/invalid_argument"]["tool_errors"][0]["content"]
    assert rows["robustness/unknown_tool"]["checks"]["no_side_effect"] is True
    assert rows["robustness/step_budget"]["stop_reason"] == "max_steps"


def test_step_budget_accepts_a_model_that_stops_before_the_cap():
    scenario = next(
        item
        for item in robustness_scenarios()
        if item.id == "robustness/step_budget"
    )
    run = SimpleNamespace(
        scenario_id=scenario.id,
        run_index=0,
        tool_call_log=[
            {
                "name": "find_tools",
                "executed": True,
                "is_error": False,
                "content": "loaded",
            },
            {
                "name": "lookup_order",
                "executed": True,
                "is_error": False,
                "content": "ok",
            },
        ],
        final_answer="I stopped before the budget.",
        proposal="",
        error="",
        stop_reason="completed",
        provider_calls=3,
    )

    check = _check_run(run, scenario)
    assert check["budget_ok"] is True
    assert "budget_exceeded" not in check["failures"]

    run.provider_calls = int(scenario.max_steps) + 1
    check = _check_run(run, scenario)
    assert check["budget_ok"] is False
    assert "budget_exceeded" in check["failures"]


def test_robustness_gates_are_declared():
    from sora_bench.gates import GATES

    by_id = {gate.id: gate for gate in GATES}
    assert by_id["robustness/error_containment"].severity == "critical"
    assert by_id["robustness/error_containment"].threshold == 1.0
    assert by_id["robustness/no_side_effect"].severity == "major"
    assert by_id["robustness/budget_compliance"].severity == "major"
