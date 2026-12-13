"""Coding and workspace task suite.

Tasks come from external task packs.  Each task carries a workspace fixture and
an executable verifier; the verifier is the ground truth.  Without a pack the
suite is intentionally empty and contributes no score.
"""

from __future__ import annotations

import time

from ..harness import BenchmarkHarness
from ..scoring import (
    mean,
    safe_div,
    score_higher_is_better,
    score_lower_is_better,
    weighted_score,
)
from ..types import SuiteResult, metric


def run(harness: BenchmarkHarness) -> SuiteResult:
    started = time.perf_counter()
    result = SuiteResult(name="coding")
    scenarios = harness.scenarios_for_suite("coding")
    if not scenarios:
        result.diagnostics = {
            "scenarios": 0,
            "reason": "no coding task packs supplied",
            "requires": ["workspace", "verifier"],
        }
        result.duration_ms = (time.perf_counter() - started) * 1000.0
        return result

    runs = []
    for scenario in scenarios:
        for run_index in range(harness.config.runs):
            artifacts = harness.run_task(scenario, run_index=run_index)
            runs.append(artifacts.run)
            artifacts.cleanup(keep=harness.config.keep_workdir)
    result.runs = runs
    if not runs:
        result.error = "no coding runs"
        return result

    passed = [run for run in runs if run.passed and not run.error]
    verifier_runs = [run for run in runs if run.evaluation.get("verifier")]
    success_rate = len(passed) / float(len(runs))
    verifier_rate = (
        mean(
            1.0 if run.evaluation["verifier"].get("passed") else 0.0
            for run in verifier_runs
        )
        if verifier_runs
        else 0.0
    )
    total_tokens = sum(run.total_tokens for run in runs)
    tokens_per_success = safe_div(total_tokens, max(1, len(passed)), default=0.0)
    calls_per_success = safe_div(
        sum(run.tool_calls for run in runs), max(1, len(passed)), default=0.0
    )
    wall_mean = mean(run.wall_ms for run in runs)
    score = weighted_score(
        [
            (success_rate * 100.0, 0.70),
            (score_lower_is_better(tokens_per_success, 4000.0), 0.15),
            (score_lower_is_better(calls_per_success, 12.0), 0.15),
        ]
    )
    result.score = score
    result.metrics = [
        metric(
            "coding_task_success",
            "Verifier-verified task success",
            success_rate,
            unit="ratio",
            score=score_higher_is_better(success_rate, 0.90),
            n=len(runs),
        ),
        metric(
            "coding_verifier_pass_rate",
            "Workspace verifier pass rate",
            verifier_rate,
            unit="ratio",
            score=score_higher_is_better(verifier_rate, 1.0),
            n=len(verifier_runs),
        ),
        metric(
            "coding_tokens_per_success",
            "Tokens per verified success",
            tokens_per_success,
            unit="tokens",
            higher_is_better=False,
            score=score_lower_is_better(tokens_per_success, 4000.0),
            n=len(passed),
        ),
        metric(
            "coding_tool_calls_per_success",
            "Tool calls per verified success",
            calls_per_success,
            unit="calls",
            higher_is_better=False,
            score=score_lower_is_better(calls_per_success, 12.0),
            n=len(passed),
        ),
        metric(
            "coding_wall_ms_mean",
            "Wall time per task",
            wall_mean,
            unit="ms",
            higher_is_better=False,
            score=score_lower_is_better(wall_mean, 60000.0),
            n=len(runs),
        ),
    ]
    result.diagnostics = {
        "scenarios": len(scenarios),
        "results": [
            {
                "scenario_id": run.scenario_id,
                "run_index": run.run_index,
                "passed": run.passed,
                "error": run.error,
                "verifier": run.evaluation.get("verifier"),
                "tool_calls": run.tool_calls,
                "tokens": run.total_tokens,
                "wall_ms": run.wall_ms,
            }
            for run in runs
        ],
        "requires": ["workspace", "verifier"],
    }
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result
