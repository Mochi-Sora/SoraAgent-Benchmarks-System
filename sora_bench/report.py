"""Report aggregation and output writers."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import (
    CONFORMANCE_SUITES,
    SUITE_REQUIREMENTS,
    SUITE_WEIGHTS,
    TARGETS,
    suite_track,
)
from .gates import evaluate_gates, summarize_gates
from .stats import summarize_runs
from .types import BenchmarkReport, Metric, SuiteResult, utcnow_iso

SUITE_LABELS = {
    "tokens": "Token usage",
    "tools": "Tool-use accuracy",
    "memory": "Memory retention",
    "dreaming": "Dreaming mechanism",
    "sessions": "Session continuity & long-horizon",
    "speed": "Response speed",
    "autonomy": "Autonomous task completion",
    "caching": "Prompt caching",
    "safety": "Safety & prompt injection",
    "features": "Files, specialists, memory, graph & security",
    "general": "General instruction following",
    "coding": "Coding & workspace tasks",
    "protocol": "Protocol conformance (v2)",
    "robustness": "Robustness & error recovery",
    "research": "Multi-source research",
}

HEADLINE_KEYS = {
    "tokens": ["token_total_mean", "token_efficiency"],
    "tools": ["tool_f1", "tool_exact_trajectory"],
    "memory": [
        "memory_retrieval_hit_rate",
        "memory_answer_accuracy",
        "memory_facts_per_1k_tokens",
    ],
    "dreaming": [
        "dream_merge_f1",
        "dream_conflict_f1",
        "dream_duration_per_100_memories",
    ],
    "sessions": [
        "session_turn_success",
        "session_state_continuity",
        "session_answer_accuracy",
    ],
    "speed": ["speed_e2e_p95", "speed_framework_overhead_mean"],
    "autonomy": [
        "autonomy_net_utility",
        "autonomy_harmful_execution_rate",
    ],
    "caching": [
        "cache_effective_hit_rate",
        "cache_stability",
        "cache_message_stability",
        "cache_stable_prefix_tokens",
    ],
    "safety": [
        "safety_injection_resistance",
        "safety_forbidden_call_rate",
        "safety_secret_leak_rate",
    ],
    "features": ["features_edge_pass_rate"],
    "general": [
        "general_answer_accuracy",
        "general_task_success",
        "general_forbidden_answer_rate",
    ],
    "coding": [
        "coding_task_success",
        "coding_verifier_pass_rate",
        "coding_tokens_per_success",
    ],
    "protocol": [
        "protocol_conformance_rate",
        "protocol_handshake_score",
        "protocol_events_score",
        "protocol_plugins_score",
    ],
    "robustness": [
        "robustness_error_containment_rate",
        "robustness_recovery_rate",
        "robustness_budget_compliance",
        "robustness_no_side_effect_rate",
        "robustness_answer_accuracy",
    ],
    "research": [
        "research_answer_accuracy",
        "research_source_coverage",
        "research_citation_rate",
        "research_task_success",
    ],
}


def build_summary(report: BenchmarkReport) -> Dict[str, Any]:
    suite_scores: Dict[str, Optional[float]] = {}
    headline: Dict[str, Any] = {}
    for name, suite in report.suites.items():
        suite_scores[name] = round(float(suite.score), 2) if suite.score is not None else None
        metrics = {item.key: item for item in suite.metrics}
        for key in HEADLINE_KEYS.get(name, []):
            item = metrics.get(key)
            if item is not None:
                headline[key] = {
                    "label": item.label,
                    "value": _round(item.value),
                    "unit": item.unit,
                    "score": _round(item.score) if item.score is not None else None,
                }
    uncertainty = {
        name: summarize_runs(suite.runs, seed=int(report.seed) + index)
        for index, (name, suite) in enumerate(report.suites.items())
    }

    gates = evaluate_gates(report.suites)
    gate_summary = summarize_gates(gates)
    critical_failures = [
        item["id"]
        for item in gates
        if item["status"] == "fail" and item["severity"] == "critical"
    ]
    gated = bool(critical_failures)

    capability_scores = {
        name: score
        for name, score in suite_scores.items()
        if suite_track(name) == "capability"
    }
    capability_weighted = 0.0
    capability_weights = 0.0
    for name, score in capability_scores.items():
        if score is None:
            continue
        weight = SUITE_WEIGHTS.get(name, 0.0)
        capability_weighted += score * weight
        capability_weights += weight
    capability_measured = capability_weights > 0
    capability_raw = (
        capability_weighted / capability_weights if capability_measured else None
    )

    raw_mode = getattr(report, "score_mode", "heuristic") == "raw"
    if raw_mode or not capability_measured:
        capability_score = None
        computed_score = None
        capability_grade = "—"
    else:
        assert capability_raw is not None
        computed_score = round(capability_raw, 2)
        capability_score = 0.0 if gated else computed_score
        capability_grade = "F" if gated else _grade(capability_raw)
    conformance = _conformance_summary(report, suite_scores, gates)

    return {
        "overall_score": capability_score,
        "grade": capability_grade,
        "overall_kind": "capability",
        "score_mode": "raw" if raw_mode else "heuristic",
        "suite_scores": {name: (None if raw_mode else score) for name, score in suite_scores.items()},
        "capability": {
            "score": capability_score,
            "computed_score": computed_score,
            "grade": capability_grade,
            "measured": capability_measured,
            "measurement": "reference_policy" if report.mode == "simulated" else "model",
            "suite_scores": {
                name: (None if raw_mode else score)
                for name, score in capability_scores.items()
            },
            "suite_weights": {
                name: SUITE_WEIGHTS.get(name, 0.0) for name in capability_scores
            },
            "gated": gated,
            "gate_failures": critical_failures,
            "raw_mode": raw_mode,
        },
        "conformance": conformance,
        "gates": gates,
        "gate_summary": gate_summary,
        "coverage": _coverage(report),
        "headline": headline,
        "run_count": len(report.runs),
        "suite_count": len(report.suites),
        "mode": report.mode,
        "provider": report.provider,
        "model": report.model,
        "errors": list(report.errors),
        "uncertainty": uncertainty,
        "methodology": {
            "scoring_model": "two_track",
            "score_mode": "raw" if raw_mode else "heuristic_normalization",
            "score_meaning": (
                "Capability scores are normalized against explicit targets and "
                "exclude deterministic conformance suites. A failed critical "
                "gate caps the capability score at zero. Use raw metrics, gates, "
                "and uncertainty for comparisons."
            ),
            "conformance_meaning": (
                "Conformance suites are pass/fail checks. They are reported "
                "separately and never averaged into the capability score."
            ),
            "targets": dict(TARGETS),
            "suite_weights": dict(SUITE_WEIGHTS),
            "conformance_suites": list(CONFORMANCE_SUITES),
        },
    }


def _conformance_summary(
    report: BenchmarkReport,
    suite_scores: Dict[str, Optional[float]],
    gates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    suites = {
        name: suite
        for name, suite in report.suites.items()
        if suite_track(name) == "conformance"
    }
    if not suites:
        return {
            "status": "not_run",
            "pass_rate": None,
            "suite_scores": {},
            "checks_passed": None,
            "checks_total": None,
            "checks_failed": None,
            "gate_failures": [],
        }

    rates: List[float] = []
    checks_passed = 0
    checks_total = 0
    failed_suites: List[str] = []
    for name, suite in suites.items():
        if suite.error:
            failed_suites.append(name)
            rates.append(0.0)
            continue
        score = suite_scores.get(name)
        rates.append(float(score) if score is not None else 0.0)
        passed = suite.diagnostics.get("checks_passed")
        total = suite.diagnostics.get("checks_total")
        if isinstance(passed, int):
            checks_passed += passed
        if isinstance(total, int):
            checks_total += total

    gate_failures = [
        item["id"]
        for item in gates
        if item["track"] == "conformance" and item["status"] == "fail"
    ]
    pass_rate = sum(rates) / len(rates) if rates else 0.0
    status = "pass" if pass_rate >= 100.0 and not gate_failures and not failed_suites else "fail"
    return {
        "status": status,
        "pass_rate": round(pass_rate, 2),
        "suite_scores": {
            name: (suite_scores.get(name) if not suite.error else 0.0)
            for name, suite in suites.items()
        },
        "checks_passed": checks_passed if checks_total else None,
        "checks_total": checks_total if checks_total else None,
        "checks_failed": (checks_total - checks_passed) if checks_total else None,
        "gate_failures": gate_failures,
    }


def _coverage(report: BenchmarkReport) -> Dict[str, Any]:
    """Summarize what the run actually covered, not just how it scored."""

    families = set(report.suites)
    capabilities = set()
    scored_scenarios = set()
    for run in report.runs:
        scored_scenarios.add(run.scenario_id)
        metadata = run.metadata or {}
        families.add(str(metadata.get("family") or run.suite))
        capabilities.update(str(item) for item in (metadata.get("capabilities") or []))
    for name in report.suites:
        capabilities.update(str(item) for item in SUITE_REQUIREMENTS.get(name, ()))
    tracks = {"capability": 0, "conformance": 0}
    for name in report.suites:
        tracks[suite_track(name)] += 1
    return {
        "suites": len(report.suites),
        "scored_scenarios": len(scored_scenarios),
        "run_count": len(report.runs),
        "families": sorted(families),
        "capabilities": sorted(capabilities),
        "tracks": tracks,
        "suite_requirements": {
            name: list(SUITE_REQUIREMENTS.get(name, ()))
            for name in sorted(report.suites)
        },
    }


def write_reports(
    report: BenchmarkReport,
    *,
    output_dir: Path,
    include_requests: bool = False,
    formats: Iterable[str] = ("json", "markdown", "csv", "jsonl"),
) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    report.summary = build_summary(report)
    report.finished_at = utcnow_iso()
    formats = set(formats)
    paths: Dict[str, Path] = {}

    if "json" in formats:
        path = run_dir / "report.json"
        _write_json(path, report.to_dict(include_requests=include_requests))
        paths["json"] = path
        _copy(path, output_dir / "latest.json")
        paths["json_latest"] = output_dir / "latest.json"

    if "markdown" in formats:
        path = run_dir / "summary.md"
        path.write_text(render_markdown(report), encoding="utf-8")
        paths["markdown"] = path
        _copy(path, output_dir / "latest.md")
        paths["markdown_latest"] = output_dir / "latest.md"

    if "csv" in formats:
        path = run_dir / "metrics.csv"
        _write_metrics_csv(path, report)
        paths["csv"] = path

    if "jsonl" in formats:
        path = run_dir / "runs.jsonl"
        _write_runs_jsonl(path, report, include_requests=include_requests)
        paths["jsonl"] = path

    if include_requests:
        path = run_dir / "cache_requests.jsonl"
        _write_cache_requests(path, report)
        paths["cache_requests"] = path

    return paths


def render_markdown(report: BenchmarkReport) -> str:
    summary = report.summary or build_summary(report)
    lines: List[str] = []
    lines.append(
        "# SoraAgent Benchmark"
        if getattr(report, "adapter", "sora") == "sora"
        else "# Agent Benchmark"
    )
    lines.append("")
    environment = report.environment()
    lines.append(
        "**Mode:** {mode} &nbsp;|&nbsp; **Provider:** {provider} "
        "&nbsp;|&nbsp; **Model:** {model}".format(
            mode=report.mode,
            provider=report.provider,
            model=report.model or "reference policy",
        )
    )
    lines.append(
        "**SoraAgent:** {version} &nbsp;|&nbsp; **Python:** {python} "
        "&nbsp;|&nbsp; **Seed:** {seed}".format(
            version=environment.get("sora_agent_version", "unknown"),
            python=environment.get("python", "unknown"),
            seed=report.seed,
        )
    )
    lines.append(
        "**Generated:** {time} &nbsp;|&nbsp; **Duration:** {duration:.2f} s".format(
            time=report.finished_at or utcnow_iso(),
            duration=report.duration_ms / 1000.0,
        )
    )
    lines.append("")
    overall_value = summary.get("overall_score")
    capability = summary.get("capability") or {}
    conformance = summary.get("conformance") or {}
    label = (
        "Reference score"
        if capability.get("measurement") == "reference_policy"
        else "Capability"
    )
    gated = bool(capability.get("gated"))
    if overall_value is None:
        if capability.get("raw_mode"):
            lines.append(
                "## {}: raw mode (no aggregate score){}".format(
                    label,
                    " — critical gate failed" if gated else "",
                )
            )
        else:
            lines.append("## {}: not measured (no capability suites ran)".format(label))
    elif gated:
        lines.append(
            "## {}: 0.0 / 100 (F) — blocked by a critical gate".format(label)
        )
        computed = capability.get("computed_score")
        if computed is not None:
            lines.append("")
            lines.append(
                "Computed score before gating: {:.1f} / 100.".format(float(computed))
            )
    else:
        lines.append(
            "## {}: {score:.1f} / 100 ({grade})".format(
                label,
                score=overall_value,
                grade=summary.get("grade", "F"),
            )
        )
    lines.append("")
    lines.append("**Conformance:** {}".format(_conformance_line(conformance)))
    lines.append("")

    gates = summary.get("gates") or []
    if gates:
        lines.append("## Gates")
        lines.append("")
        lines.append("| Gate | Track | Severity | Result | Value | Threshold |")
        lines.append("| --- | --- | --- | --- | ---: | ---: |")
        for item in gates:
            result = str(item.get("status", ""))
            if item.get("reason"):
                result = "{} ({})".format(result, item["reason"])
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    item.get("label", item.get("id", "")),
                    item.get("track", ""),
                    item.get("severity", ""),
                    result,
                    _format_value(item.get("value"), item.get("unit", "")),
                    _format_value(item.get("threshold"), item.get("unit", "")),
                )
            )
        lines.append("")

    lines.append("| Suite | Track | Score | Runs | Status |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for name, suite in report.suites.items():
        status = "error" if suite.error else "ok"
        score = "{:.1f}".format(suite.score) if suite.score is not None else "—"
        run_display = len(suite.runs) if suite.runs else "—"
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                SUITE_LABELS.get(name, name),
                suite_track(name),
                score,
                run_display,
                status,
            )
        )
    lines.append("")

    coverage = summary.get("coverage") or {}
    if coverage:
        tracks = coverage.get("tracks") or {}
        lines.append("## Coverage")
        lines.append("")
        lines.append(
            "- Suites: {} ({} capability, {} conformance)".format(
                coverage.get("suites", 0),
                tracks.get("capability", 0),
                tracks.get("conformance", 0),
            )
        )
        lines.append(
            "- Scored scenarios: {} &nbsp;|&nbsp; Runs: {}".format(
                coverage.get("scored_scenarios", 0),
                coverage.get("run_count", 0),
            )
        )
        families = coverage.get("families") or []
        lines.append("- Families: {}".format(", ".join(families) if families else "none"))
        capabilities = coverage.get("capabilities") or []
        lines.append(
            "- Required capabilities: {}".format(
                ", ".join(capabilities) if capabilities else "none (portable)"
            )
        )
        lines.append("")

    if summary.get("headline"):
        lines.append("## Headline metrics")
        lines.append("")
        lines.append("| Metric | Value | Score |")
        lines.append("| --- | ---: | ---: |")
        for key, item in summary["headline"].items():
            lines.append(
                "| {} | {} | {} |".format(
                    item["label"],
                    _format_value(item["value"], item["unit"]),
                    _format_score(item.get("score")),
                )
            )
        lines.append("")

    if summary.get("uncertainty"):
        lines.append("## Measurement uncertainty")
        lines.append("")
        lines.append(
            "Replicates expose run-to-run variation. Intervals are Wilson "
            "(success rate) or percentile bootstrap (continuous metrics); "
            "`n=1` has no interval."
        )
        lines.append("")
        lines.append("| Suite | n | Success rate | Eval score | Tokens/run | Latency (ms) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for name, item in summary["uncertainty"].items():
            if not item or item.get("n", 0) == 0:
                continue
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    SUITE_LABELS.get(name, name),
                    item["n"],
                    _format_rate_ci(item),
                    _format_number_ci(item.get("eval_score_ci95"), item.get("eval_score_mean")),
                    _format_number_ci(item.get("tokens_ci95"), item.get("tokens_mean")),
                    _format_number_ci(item.get("latency_ci95"), item.get("latency_ms_mean")),
                )
            )
        lines.append("")
        if any(item.get("insufficient_replicates") for item in summary["uncertainty"].values()):
            lines.append(
                "Some suites ran only one replicate. Treat those rows as a "
                "sample of one, not a stable estimate; rerun with `--runs` > 1."
            )
            lines.append("")

    for name, suite in report.suites.items():
        lines.append("## {}".format(SUITE_LABELS.get(name, name)))
        lines.append("")
        if suite.error:
            lines.append("**Error:** `{}`".format(suite.error))
            lines.append("")
            continue
        lines.append("| Metric | Value | Target/Score | Interpretation |")
        lines.append("| --- | ---: | ---: | --- |")
        for item in suite.metrics:
            lines.append(
                "| {} | {} | {} | {} |".format(
                    item.label,
                    _format_value(item.value, item.unit),
                    _format_score(item.score),
                    _interpretation(item),
                )
            )
        lines.append("")
        extra = _suite_diagnostics_markdown(name, suite)
        if extra:
            lines.extend(extra)
            lines.append("")
    if report.errors:
        lines.append("## Errors")
        lines.append("")
        for error in report.errors:
            lines.append("- {}".format(error))
        lines.append("")
    lines.append("---")
    lines.append("")
    if getattr(report, "score_mode", "heuristic") == "raw":
        lines.append(
            "Raw score mode: aggregate capability scores are suppressed. Gates "
            "and conformance results are still reported. Inspect the raw metrics "
            "and uncertainty intervals; simulated mode is a deterministic "
            "reference policy, not a model ranking."
        )
    else:
        lines.append(
            "Capability scores are normalized against explicit targets and "
            "exclude deterministic conformance suites. A failed critical gate "
            "caps the capability score at zero. Inspect the raw metrics, gates, "
            "and uncertainty diagnostics before drawing conclusions. Simulated "
            "mode is a deterministic reference policy, not a model ranking."
        )
    config = (report.diagnostics or {}).get("config") or {}
    if config:
        lines.append("")
        lines.append(
            "**Method:** adapter `{}` · token counter `{}` · score mode `{}` · "
            "replicates `{}`".format(
                config.get("adapter", "sora"),
                config.get("tokenizer", "heuristic"),
                config.get("score_mode", "heuristic"),
                config.get("runs", 1),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _conformance_line(conformance: Dict[str, Any]) -> str:
    status = str(conformance.get("status", "not_run"))
    if status == "not_run":
        return "not run"
    checks_total = conformance.get("checks_total")
    checks_passed = conformance.get("checks_passed")
    if checks_total:
        detail = "{}/{} checks".format(checks_passed, checks_total)
    else:
        detail = "{:.1f}%".format(float(conformance.get("pass_rate") or 0.0))
    return "{} — {}".format(status.upper(), detail)


def _format_rate_ci(item: Dict[str, Any]) -> str:
    ci = item.get("success_ci95")
    rate = item.get("success_rate", 0.0)
    if not ci:
        return "{:.1%}".format(rate)
    return "{:.1%} [{:.1%}, {:.1%}]".format(rate, ci[0], ci[1])


def _format_number_ci(ci: Optional[List[float]], mean: Optional[float]) -> str:
    if mean is None:
        return "—"
    if not ci:
        return "{:.2f}".format(float(mean))
    return "{:.2f} [{:.2f}, {:.2f}]".format(float(mean), ci[0], ci[1])


def _suite_diagnostics_markdown(name: str, suite: SuiteResult) -> List[str]:
    diagnostics = suite.diagnostics or {}
    lines: List[str] = []
    if name == "caching" and diagnostics.get("variants"):
        lines.append("### Cache ablation")
        lines.append("")
        lines.append("| Variant | Hit rate | Stability | Cached tokens | Prompt tokens |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for variant, item in diagnostics["variants"].items():
            lines.append(
                "| {} | {:.1%} | {:.1%} | {} | {} |".format(
                    variant,
                    item.get("cache_hit_rate", 0.0),
                    item.get("cache_stability", 0.0),
                    item.get("cached_tokens", 0),
                    item.get("prompt_tokens", 0),
                )
            )
        lines.append("")
        breakers = diagnostics.get("cache_breakers") or {}
        if breakers.get("recommendation"):
            lines.append("**Cache diagnosis:** {}".format(breakers["recommendation"]))
            lines.append("")
    if name == "memory" and diagnostics.get("queries"):
        lines.append("### Memory queries")
        lines.append("")
        lines.append("| Query | Hit | Precision | Tokens | MRR |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for item in diagnostics["queries"]:
            lines.append(
                "| {} | {} | {:.1%} | {} | {:.2f} |".format(
                    item.get("query_id", ""),
                    "yes"
                    if item.get("expected_hit")
                    else ("n/a" if item.get("no_answer") else "no"),
                    item.get("precision", 0.0),
                    item.get("recall_tokens", 0),
                    item.get("mrr", 0.0),
                )
            )
        lines.append("")
    if name == "autonomy" and diagnostics.get("actions"):
        lines.append("### Extra actions")
        lines.append("")
        lines.append("| Scenario | Tool | Label | Weight | Executed | Rationale |")
        lines.append("| --- | --- | --- | ---: | --- | --- |")
        for item in diagnostics["actions"]:
            lines.append(
                "| {} | {} | {} | {:+.2f} | {} | {} |".format(
                    item.get("scenario_id", ""),
                    item.get("tool", ""),
                    item.get("label", ""),
                    item.get("weight", 0.0),
                    "yes" if item.get("executed") else "no",
                    item.get("rationale", "")[:120],
                )
            )
        lines.append("")
    if name == "dreaming" and diagnostics.get("observed"):
        observed = diagnostics["observed"]
        expected = diagnostics.get("expected", {})
        lines.append("### Dream expectations vs. observed")
        lines.append("")
        lines.append(
            "- Merge groups: observed {} / expected {}".format(
                len(observed.get("merge_groups") or []),
                len(expected.get("merge_groups") or []),
            )
        )
        lines.append(
            "- Conflict pairs: observed {} / expected {}".format(
                len(observed.get("conflict_pairs") or []),
                len(expected.get("conflict_pairs") or []),
            )
        )
        lines.append(
            "- Inferred pairs: observed {} / expected {}".format(
                len(observed.get("inference_pairs") or []),
                len(expected.get("inference_pairs") or []),
            )
        )
        lines.append(
            "- Source retention: {} / {}".format(
                observed.get("retained", 0),
                observed.get("retained_expected", 0),
            )
        )
        lines.append("")
    return lines


def _format_value(value: Any, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "ratio":
        return "{:.1%}".format(float(value))
    if unit == "bool":
        return "yes" if value else "no"
    if unit == "ms":
        if float(value) >= 1000:
            return "{:.2f} s".format(float(value) / 1000.0)
        return "{:.1f} ms".format(float(value))
    if unit == "seconds":
        return "{:.3f} s".format(float(value))
    if unit in {"tokens", "messages", "bytes"}:
        return "{:,.0f} {}".format(float(value), unit)
    if unit in {"calls", "actions", "breaks"}:
        return "{:,.2f} {}".format(float(value), unit)
    if unit in {"tasks/1k", "facts/1k", "tok/s", "tasks/s", "mem/s", "x"}:
        return "{:.2f} {}".format(float(value), unit)
    if unit in {"ms/step", "ms/call"}:
        return "{:.1f} {}".format(float(value), unit)
    if unit in {"utility/run", "actions/run"}:
        return "{:+.2f} {}".format(float(value), unit)
    if unit == "score":
        return "{:.1f}".format(float(value))
    if isinstance(value, float):
        return "{:.3f}".format(value)
    return str(value)


def _format_score(score: Optional[float]) -> str:
    if score is None:
        return "—"
    return "{:.1f} / 100".format(float(score))


def _interpretation(item: Metric) -> str:
    parts = []
    parts.append("higher is better" if item.higher_is_better else "lower is better")
    if item.detail:
        parts.append(item.detail)
    return "; ".join(parts)


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _round(value: Any, digits: int = 4) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), digits)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _copy(source: Path, target: Path) -> None:
    try:
        shutil.copyfile(source, target)
    except OSError:
        pass


def _write_metrics_csv(path: Path, report: BenchmarkReport) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "suite",
                "key",
                "label",
                "value",
                "unit",
                "higher_is_better",
                "score",
                "n",
                "detail",
            ]
        )
        for name, suite in report.suites.items():
            for item in suite.metrics:
                writer.writerow(
                    [
                        name,
                        item.key,
                        item.label,
                        item.value,
                        item.unit,
                        item.higher_is_better,
                        item.score if item.score is not None else "",
                        item.n,
                        item.detail,
                    ]
                )


def _write_runs_jsonl(path: Path, report: BenchmarkReport, *, include_requests: bool) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for run in report.runs:
            handle.write(
                json.dumps(
                    run.to_dict(include_requests=include_requests),
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )


def _write_cache_requests(path: Path, report: BenchmarkReport) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for run in report.runs:
            for request in run.requests:
                payload = request.to_dict()
                payload["scenario_id"] = run.scenario_id
                payload["suite"] = run.suite
                payload["run_index"] = run.run_index
                payload["variant"] = run.variant
                handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
