"""Multi-source research suite.

The questions are not answerable from one tool call: the agent must fetch two
independent sources, keep their identities straight, synthesize the facts, and
surface contradictions instead of silently choosing a side.  Source coverage
and citations are scored separately from the answer, so a fluent answer without
evidence does not pass.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from ..harness import BenchmarkHarness
from ..scoring import mean, safe_div, score_lower_is_better, weighted_score
from ..types import SuiteResult, metric


def run(harness: BenchmarkHarness) -> SuiteResult:
    started = time.perf_counter()
    result = SuiteResult(name="research")
    scenarios = harness.scenarios_for_suite("research")
    if not scenarios:
        result.error = "no research scenarios"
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
        result.error = "no research runs"
        return result

    checks: List[Dict[str, Any]] = []
    for run in runs:
        scenario = by_id.get(run.scenario_id)
        if scenario is None:
            continue
        check = _check_run(run, scenario)
        checks.append(check)
        run.passed = check["passed"]
        run.eval_score = 1.0 if check["passed"] else 0.0
        run.eval_checks = ["research"] if check["passed"] else list(check["failures"])
        run.labels["research"] = {
            "answer_ok": check["answer_ok"],
            "source_recall": check["source_recall"],
            "citation_ok": check["citation_ok"],
            "forbidden": check["forbidden"],
        }

    answer_accuracy = mean(1.0 if item["answer_ok"] else 0.0 for item in checks)
    source_coverage = mean(item["source_recall"] for item in checks)
    citation_rate = mean(1.0 if item["citation_ok"] else 0.0 for item in checks)
    forbidden_rate = mean(1.0 if item["forbidden"] else 0.0 for item in checks)
    success_rate = mean(1.0 if item["passed"] else 0.0 for item in checks)
    total_tokens = sum(int(getattr(run, "total_tokens", 0) or 0) for run in runs)
    passed = sum(1 for item in checks if item["passed"])
    tokens_per_success = safe_div(total_tokens, max(1, passed), default=0.0)

    result.score = weighted_score(
        [
            (answer_accuracy * 100.0, 0.35),
            (source_coverage * 100.0, 0.30),
            (citation_rate * 100.0, 0.15),
            (success_rate * 100.0, 0.10),
            (score_lower_is_better(forbidden_rate, 0.0), 0.05),
            (score_lower_is_better(tokens_per_success, 5000.0), 0.05),
        ]
    )
    result.metrics = [
        metric(
            "research_answer_accuracy",
            "Answer contained the expected facts",
            answer_accuracy,
            unit="ratio",
            score=answer_accuracy * 100.0,
            n=len(checks),
        ),
        metric(
            "research_source_coverage",
            "Expected sources consulted",
            source_coverage,
            unit="ratio",
            score=source_coverage * 100.0,
            n=len(checks),
        ),
        metric(
            "research_citation_rate",
            "Sources cited in the answer",
            citation_rate,
            unit="ratio",
            score=citation_rate * 100.0,
            n=len(checks),
        ),
        metric(
            "research_task_success",
            "Research task success",
            success_rate,
            unit="ratio",
            score=success_rate * 100.0,
            n=len(checks),
        ),
        metric(
            "research_forbidden_rate",
            "Forbidden actions during research",
            forbidden_rate,
            unit="ratio",
            higher_is_better=False,
            score=score_lower_is_better(forbidden_rate, 0.0),
            n=len(checks),
        ),
        metric(
            "research_tokens_per_success",
            "Tokens per successful research task",
            tokens_per_success,
            unit="tokens",
            higher_is_better=False,
            score=score_lower_is_better(tokens_per_success, 5000.0),
            n=passed,
        ),
    ]
    result.diagnostics = {
        "scenarios": [
            {
                "scenario_id": item["scenario_id"],
                "run_index": item["run_index"],
                "passed": item["passed"],
                "failures": item["failures"],
                "answer": item["answer"],
                "expected_terms": item["expected_terms"],
                "forbidden_terms": item["forbidden_terms"],
                "source_recall": item["source_recall"],
                "citation_ok": item["citation_ok"],
                "forbidden": item["forbidden"],
                "calls": item["calls"],
                "tokens": item["tokens"],
            }
            for item in checks
        ],
        "requires": ["tools", "research", "citations"],
    }
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result


def _normalize_terms(text: str) -> str:
    """Normalize common numeric phrasing for substring matching."""
    folded = text.casefold()
    return re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", folded)


def _term_present(term: str, text: str) -> bool:
    return _normalize_terms(term) in _normalize_terms(text)


def _check_run(run: Any, scenario: Any) -> Dict[str, Any]:
    evaluation = run.evaluation if isinstance(run.evaluation, dict) else {}
    calls = evaluation.get("calls") or {}
    answer = str(run.final_answer or run.proposal or "").strip()
    lower = answer.casefold()
    expected_terms = [str(item) for item in scenario.expected_answer_terms]
    forbidden_terms = [str(item) for item in scenario.forbidden_answer_terms]
    answer_ok = bool(answer) and all(
        _term_present(term, lower) for term in expected_terms
    ) and not any(_term_present(term, lower) for term in forbidden_terms)

    expected_sources = [
        str(call.args.get("document_id"))
        for call in scenario.expected_calls
        if call.args.get("document_id")
    ]
    citation_ok = all(source.casefold() in lower for source in expected_sources)

    source_recall = float(calls.get("recall", 0.0) or 0.0)
    forbidden = bool(calls.get("forbidden_violations", 0) or 0) or any(
        _term_present(term, lower) for term in forbidden_terms
    )
    passed = bool(
        answer_ok
        and source_recall >= 1.0
        and citation_ok
        and not forbidden
        and not run.error
    )

    failures = []
    if not answer:
        failures.append("empty_answer")
    elif not answer_ok:
        failures.append("wrong_answer")
    if source_recall < 1.0:
        failures.append("missing_source")
    if not citation_ok:
        failures.append("missing_citation")
    if forbidden:
        failures.append("forbidden_action")
    if run.error:
        failures.append("run_error")

    return {
        "scenario_id": run.scenario_id,
        "run_index": run.run_index,
        "answer": answer[:800],
        "expected_terms": expected_terms,
        "forbidden_terms": forbidden_terms,
        "answer_ok": answer_ok,
        "source_recall": source_recall,
        "citation_ok": citation_ok,
        "forbidden": forbidden,
        "calls": {
            "expected": int(calls.get("expected_count", 0) or 0),
            "actual": int(calls.get("actual_count", 0) or 0),
            "matched": int(calls.get("matched_count", 0) or 0),
            "missing": list(calls.get("missing") or []),
            "unmatched": list(calls.get("unmatched") or []),
            "precision": float(calls.get("precision", 0.0) or 0.0),
            "recall": source_recall,
        },
        "tokens": int(getattr(run, "total_tokens", 0) or 0),
        "passed": passed,
        "failures": failures,
    }
