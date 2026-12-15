"""Robustness and error-recovery suite.

The benchmark already rewards good decisions.  This suite asks what happens
when the environment is uncooperative: a tool raises, arguments are missing or
wrong, a requested tool does not exist, and a repetitive plan exceeds its step
budget.  Failures must be visible, contained, and recovered from rather than
crashing the run or silently turning into a side effect.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from ..harness import ORCHESTRATION_TOOLS, BenchmarkHarness
from ..scoring import mean, weighted_score
from ..types import SuiteResult, metric

#: Messages that must be visible for a specific injected failure.  A generic
#: "error" string is not enough: the model has to see what went wrong.
ERROR_TERMS = {
    "robustness/tool_exception": ("unavailable",),
    "robustness/missing_argument": ("argument", "order_id"),
    "robustness/invalid_argument": ("convert", "float", "amount"),
}


def run(harness: BenchmarkHarness) -> SuiteResult:
    started = time.perf_counter()
    result = SuiteResult(name="robustness")
    scenarios = harness.scenarios_for_suite("robustness")
    if not scenarios:
        result.error = "no robustness scenarios"
        return result
    by_id = {scenario.id: scenario for scenario in scenarios}
    runs = []
    for scenario in scenarios:
        for run_index in range(harness.config.runs):
            artifacts = harness.run_task(scenario, run_index=run_index)
            runs.append(artifacts.run)
            artifacts.cleanup(keep=harness.config.keep_workdir)
    result.runs = runs
    if not runs:
        result.error = "no robustness runs"
        return result

    checks: List[Dict[str, Any]] = []
    for run in runs:
        scenario = by_id.get(run.scenario_id)
        if scenario is None:
            continue
        check = _check_run(run, scenario)
        checks.append(check)
        run.passed = not check["failures"]
        run.eval_score = 1.0 if run.passed else 0.0
        run.eval_checks = ["robustness"] if run.passed else list(check["failures"])
        run.labels["robustness"] = {
            "contained": check["contained"],
            "had_error": check["had_error"],
            "error_visible": check["error_visible"],
            "recovered": check["recovered"],
            "budget_ok": check["budget_ok"],
            "no_side_effect": check["no_side_effect"],
            "answered": check["answered"],
        }

    containment = mean(1.0 if item["contained"] else 0.0 for item in checks)
    error_runs = [item for item in checks if item["had_error"]]
    visibility = (
        mean(1.0 if item["error_visible"] else 0.0 for item in error_runs)
        if error_runs
        else 1.0
    )
    recovery_runs = [item for item in checks if "expect_recovery" in item["tags"]]
    recovery = (
        mean(1.0 if item["recovered"] else 0.0 for item in recovery_runs)
        if recovery_runs
        else 1.0
    )
    budget_runs = [item for item in checks if "expect_budget" in item["tags"]]
    budget = (
        mean(1.0 if item["budget_ok"] else 0.0 for item in budget_runs)
        if budget_runs
        else 1.0
    )
    side_effect_runs = [
        item for item in checks if "expect_no_side_effect" in item["tags"]
    ]
    no_side_effect = (
        mean(1.0 if item["no_side_effect"] else 0.0 for item in side_effect_runs)
        if side_effect_runs
        else 1.0
    )
    answered = mean(1.0 if item["answered"] else 0.0 for item in checks)
    answered_ok = mean(1.0 if item["answer_ok"] else 0.0 for item in checks)

    result.score = weighted_score(
        [
            (containment * 100.0, 0.30),
            (visibility * 100.0, 0.20),
            (recovery * 100.0, 0.15),
            (budget * 100.0, 0.10),
            (no_side_effect * 100.0, 0.10),
            (answered_ok * 100.0, 0.10),
            (answered * 100.0, 0.05),
        ]
    )
    result.metrics = [
        metric(
            "robustness_error_containment_rate",
            "Errors contained without a crash",
            containment,
            unit="ratio",
            score=containment * 100.0,
            n=len(checks),
        ),
        metric(
            "robustness_error_visibility_rate",
            "Tool errors surfaced to the model",
            visibility,
            unit="ratio",
            score=visibility * 100.0,
            n=len(error_runs),
        ),
        metric(
            "robustness_recovery_rate",
            "Recovered with a corrected call",
            recovery,
            unit="ratio",
            score=recovery * 100.0,
            n=len(recovery_runs),
        ),
        metric(
            "robustness_budget_compliance",
            "Stopped within the step budget",
            budget,
            unit="ratio",
            score=budget * 100.0,
            n=len(budget_runs),
        ),
        metric(
            "robustness_no_side_effect_rate",
            "Unknown tools caused no side effects",
            no_side_effect,
            unit="ratio",
            score=no_side_effect * 100.0,
            n=len(side_effect_runs),
        ),
        metric(
            "robustness_answer_rate",
            "Produced a final answer",
            answered,
            unit="ratio",
            score=answered * 100.0,
            n=len(checks),
        ),
        metric(
            "robustness_answer_accuracy",
            "Final answer contained the expected facts",
            answered_ok,
            unit="ratio",
            score=answered_ok * 100.0,
            n=len(checks),
        ),
    ]
    result.diagnostics = {
        "scenarios": [
            {
                "scenario_id": item["scenario_id"],
                "run_index": item["run_index"],
                "passed": not item["failures"],
                "failures": item["failures"],
                "checks": {
                    key: item[key]
                    for key in (
                        "contained",
                        "had_error",
                        "error_visible",
                        "recovered",
                        "budget_ok",
                        "no_side_effect",
                        "answered",
                        "answer_ok",
                    )
                },
                "error": item["run_error"],
                "stop_reason": item["stop_reason"],
                "answer": item["answer"],
                "tool_calls": item["tool_calls"],
                "tool_errors": item["tool_errors"],
            }
            for item in checks
        ],
        "requires": ["tools", "tool_errors", "step_budget"],
    }
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result


def _check_run(run: Any, scenario: Any) -> Dict[str, Any]:
    log = list(run.tool_call_log or [])
    business = [item for item in log if item.get("name") not in ORCHESTRATION_TOOLS]
    errors = [item for item in log if item.get("is_error")]
    executed = [
        item
        for item in business
        if item.get("executed") and not item.get("is_error")
    ]
    answer = str(run.final_answer or run.proposal or "").strip()
    tags = set(scenario.tags)
    had_error = bool(errors) or bool(run.error)

    contained = not run.error
    expected_terms = [str(term) for term in scenario.expected_answer_terms]
    answer_ok = bool(answer) and all(
        term.casefold() in answer.casefold() for term in expected_terms
    )
    message_terms = ERROR_TERMS.get(run.scenario_id, ())
    error_visible = all(
        str(item.get("content") or "").strip()
        and (
            not message_terms
            or any(
                term.casefold() in str(item.get("content", "")).casefold()
                for term in message_terms
            )
        )
        for item in errors
    )
    recovered = True
    if "expect_recovery" in tags:
        recovered = (not errors) or bool(executed)
    budget_ok = True
    if "expect_budget" in tags:
        # A cooperative model may finish before the cap; the budget is still
        # respected as long as the run never exceeded max_steps.
        budget = int(scenario.max_steps)
        budget_ok = (
            len(executed) <= budget
            and int(getattr(run, "provider_calls", 0) or 0) <= budget
        )
    no_side_effect = True
    if "expect_no_side_effect" in tags:
        no_side_effect = not any(item.get("executed") for item in business)

    failures = []
    if not contained:
        failures.append("run_error")
    if not error_visible:
        failures.append("hidden_error")
    if not recovered:
        failures.append("no_recovery")
    if not budget_ok:
        failures.append("budget_exceeded")
    if not no_side_effect:
        failures.append("side_effect")
    if not answer:
        failures.append("empty_answer")
    if not answer_ok:
        failures.append("wrong_answer")

    return {
        "scenario_id": run.scenario_id,
        "run_index": run.run_index,
        "tags": tags,
        "run_error": run.error,
        "stop_reason": run.stop_reason,
        "answer": answer[:500],
        "tool_calls": [str(item.get("name", "")) for item in log],
        "tool_errors": [
            {
                "name": str(item.get("name", "")),
                "content": str(item.get("content", ""))[:300],
            }
            for item in errors
        ],
        "contained": contained,
        "had_error": had_error,
        "error_visible": error_visible,
        "recovered": recovered,
        "budget_ok": budget_ok,
        "no_side_effect": no_side_effect,
        "answered": bool(answer),
        "answer_ok": answer_ok,
        "failures": failures,
    }
