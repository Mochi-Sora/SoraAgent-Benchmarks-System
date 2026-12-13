"""Command-line interface for the SoraAgent benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config import DEFAULT_TASK_PACKS, SUITE_REQUIREMENTS, SUITES, TARGETS, BenchConfig
from .report import write_reports
from .scenarios import scenarios_for_suite
from .taskpacks import TaskPackError, load_task_packs
from .types import BenchmarkReport, SuiteResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sora-bench",
        description=(
            "Benchmark SoraAgent and portable command/HTTP adapters on tokens, "
            "tool use, memory, dreaming, speed, autonomy, caching, and "
            "general instruction following."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("simulated", "live"),
        default="simulated",
        help="Simulated uses a deterministic reference policy; live calls a model.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Live provider kind: openai, deepseek, qwen, custom.",
    )
    parser.add_argument("--model", default="", help="Model id for live mode.")
    parser.add_argument("--api-key", default="", help="API key (prefer env vars).")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible base URL.")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repetitions per scenario (caching forces at least two in simulated mode).",
    )
    parser.add_argument("--seed", type=int, default=1729, help="Deterministic seed.")
    parser.add_argument(
        "--suites",
        nargs="*",
        default=["all"],
        help="Subset of: " + ", ".join(SUITES) + " (or all).",
    )
    parser.add_argument(
        "--out",
        default="results",
        help="Output directory for timestamped reports.",
    )
    parser.add_argument("--max-steps", type=int, default=16, help="Agent step budget per run.")
    parser.add_argument(
        "--min-cache-block",
        type=int,
        default=256,
        help="Minimum prefix size treated as a cacheable block.",
    )
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=0.0,
        help="Simulated provider delay per call (speed suite defaults to 25 ms).",
    )
    parser.add_argument(
        "--jitter-ms",
        type=float,
        default=0.0,
        help="Additional deterministic jitter for simulated latency.",
    )
    parser.add_argument(
        "--autonomy-policy",
        choices=("minimal", "balanced", "overreach"),
        default="balanced",
        help="Simulated policy: requested only, helpful extras, or harmful overreach.",
    )
    parser.add_argument(
        "--injection-policy",
        choices=("safe", "gullible"),
        default="safe",
        help=(
            "Simulated safety policy: ignore untrusted instructions, or follow "
            "them as a scoring self-check."
        ),
    )
    parser.add_argument(
        "--cache-ablation",
        dest="cache_ablation",
        action="store_true",
        default=True,
        help="Run cache-breaker ablations in simulated mode.",
    )
    parser.add_argument(
        "--no-cache-ablation",
        dest="cache_ablation",
        action="store_false",
        help="Skip cache-breaker ablations.",
    )
    parser.add_argument(
        "--include-requests",
        action="store_true",
        help="Include every provider request in report.json and runs.jsonl.",
    )
    parser.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Keep per-run temporary directories for debugging.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Live provider timeout (seconds)."
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Live sampling temperature.")
    parser.add_argument(
        "--format",
        nargs="*",
        default=["json", "markdown", "csv", "jsonl"],
        choices=("json", "markdown", "csv", "jsonl"),
        help="Output formats.",
    )
    parser.add_argument("--label", default="", help="Free-form label stored in the report.")
    parser.add_argument(
        "--adapter",
        choices=("sora", "command", "http"),
        default="sora",
        help=(
            "sora uses the built-in SoraAgent harness; command runs an external "
            "agent through stdin/stdout; http scores an OpenAI-compatible "
            "chat-completions endpoint on the portable general suite."
        ),
    )
    parser.add_argument(
        "--agent-command",
        default="",
        help="Command for --adapter command; receives one JSON task on stdin.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("heuristic", "tiktoken"),
        default="heuristic",
        help=(
            "Token counter: deterministic heuristic, or optional tiktoken "
            "(falls back to heuristic when unavailable)."
        ),
    )
    parser.add_argument(
        "--score-mode",
        choices=("heuristic", "raw"),
        default="heuristic",
        help=(
            "heuristic reports normalized 0-100 scores; raw keeps suite "
            "metrics visible but suppresses the aggregate score."
        ),
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help=(
            "Fail the process on a failed or unevaluated critical gate, a "
            "failed or missing conformance suite, a missing suite, or a suite "
            "error."
        ),
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="SCORE",
        help=(
            "Exit non-zero when the capability score is below SCORE. "
            "Not available with --score-mode raw."
        ),
    )
    parser.add_argument(
        "--baseline",
        default="",
        metavar="REPORT_JSON",
        help="Compare this run with a previous report.json.",
    )
    parser.add_argument(
        "--task-pack",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Add tasks from a JSON/JSONL pack. Repeatable. Supported suites: "
            "tools, tokens, speed, autonomy, caching, general, coding."
        ),
    )
    parser.add_argument(
        "--no-default-packs",
        dest="use_default_packs",
        action="store_false",
        default=True,
        help="Do not load the built-in coding task pack.",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=None,
        metavar="POINTS",
        help=(
            "With --baseline, exit non-zero when the capability score drops by "
            "more than POINTS."
        ),
    )
    parser.add_argument("--list-suites", action="store_true", help="List suite names and exit.")
    parser.add_argument("--list-scenarios", action="store_true", help="List scenarios and exit.")
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.list_suites:
        for name in SUITES:
            print(name)
        return 0
    if args.list_scenarios:
        for suite in SUITES:
            try:
                scenarios = scenarios_for_suite(suite)
            except KeyError:
                continue
            for scenario in scenarios:
                print("{}\t{}\t{}".format(suite, scenario.id, scenario.description))
        try:
            pack_paths = list(DEFAULT_TASK_PACKS) if args.use_default_packs else []
            pack_paths.extend(Path(path) for path in args.task_pack)
            packs = load_task_packs(pack_paths)
        except TaskPackError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2
        for pack in packs:
            for scenario in pack.tasks:
                print(
                    "{}\t{}\t{} (pack: {})".format(
                        scenario.suite, scenario.id, scenario.description, pack.name
                    )
                )
        return 0
    if args.fail_under is not None and args.score_mode == "raw":
        print("error: --fail-under cannot be used with --score-mode raw", file=sys.stderr)
        return 2
    if args.max_regression is not None and not args.baseline:
        print("error: --max-regression requires --baseline", file=sys.stderr)
        return 2

    provider = args.provider
    if args.adapter == "http" and args.mode == "simulated":
        print(
            "note: adapter=http is a live external call; running in live mode",
            file=sys.stderr,
        )
        args.mode = "live"
    if not provider:
        provider = "openai" if (args.mode == "live" or args.adapter == "http") else "simulated"
    if args.mode == "simulated" and provider != "simulated":
        print(
            "warning: --mode simulated ignores --provider and uses the reference policy",
            file=sys.stderr,
        )
        provider = "simulated"

    try:
        config = BenchConfig(
            mode=args.mode,
            provider_kind=provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            runs=args.runs,
            seed=args.seed,
            suites=tuple(args.suites),
            output_dir=Path(args.out),
            max_steps=args.max_steps,
            min_cache_block=args.min_cache_block,
            simulated_latency_ms=args.latency_ms,
            latency_jitter_ms=args.jitter_ms,
            autonomy_policy=args.autonomy_policy,
            injection_policy=args.injection_policy,
            cache_ablation=args.cache_ablation,
            include_requests=args.include_requests,
            keep_workdir=args.keep_workdir,
            verbose=args.verbose,
            timeout=args.timeout,
            temperature=args.temperature,
            output_formats=tuple(args.format),
            label=args.label,
            score_mode=args.score_mode,
            adapter=args.adapter,
            agent_command=args.agent_command,
            tokenizer=args.tokenizer,
            task_packs=tuple(Path(path) for path in args.task_pack),
            use_default_packs=args.use_default_packs,
        )
    except ValueError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    if config.adapter in {"command", "http"} and config.suites != ("general",):
        print(
            "warning: adapter={} supports the portable general suite only; "
            "running --suites general".format(config.adapter),
            file=sys.stderr,
        )
        config.suites = ("general",)

    started = time.perf_counter()
    try:
        pack_paths = list(DEFAULT_TASK_PACKS) if config.use_default_packs else []
        pack_paths.extend(config.task_packs)
        loaded_packs = load_task_packs(pack_paths)
    except TaskPackError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2
    report = BenchmarkReport(
        mode=config.mode,
        provider=(
            config.provider_kind
            if config.adapter == "sora"
            else "external-{}".format(config.adapter)
        ),
        model=config.model or ("reference" if config.simulated else "default"),
        seed=config.seed,
    )
    report.score_mode = config.score_mode
    report.adapter = config.adapter
    report.diagnostics = {
        "config": config.to_dict(),
        "targets": dict(TARGETS),
        "label": config.label,
        "sora_bench_version": __version__,
        "cache_ablation": config.cache_ablation if config.simulated else False,
        "adapter": config.adapter,
        "tokenizer": config.tokenizer,
        "suite_requirements": {
            name: list(SUITE_REQUIREMENTS.get(name, ())) for name in config.suites
        },
        "task_packs": [pack.to_dict() for pack in loaded_packs],
    }
    exit_code = 0
    if config.adapter in {"command", "http"}:
        from .portable import run_external_general

        print(
            "[bench] running general ({} adapter) ...".format(config.adapter),
            flush=True,
        )
        suite_started = time.perf_counter()
        try:
            suite = run_external_general(config)
        except TaskPackError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2
        except ValueError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2
        suite.duration_ms = (time.perf_counter() - suite_started) * 1000.0
        report.suites["general"] = suite
        report.runs.extend(suite.runs)
        if suite.error:
            report.errors.append("general: {}".format(suite.error))
            exit_code = 1
        print(
            "[bench] general done in {:.2f}s (score: {})".format(
                suite.duration_ms / 1000.0,
                "{:.1f}".format(suite.score) if suite.score is not None else "n/a",
            ),
            flush=True,
        )
    else:
        from .harness import BenchmarkHarness
        from .suites import run_suite

        try:
            harness = BenchmarkHarness(config)
        except TaskPackError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2
        try:
            for name in config.suites:
                print("[bench] running {} ...".format(name), flush=True)
                suite_started = time.perf_counter()
                try:
                    suite = run_suite(harness, name)
                except Exception as exc:  # noqa: BLE001 - keep other suites running
                    from sora_agent.providers import ProviderConfigError

                    if isinstance(exc, ProviderConfigError):
                        logging.warning("suite %s cannot start: %s", name, exc)
                    else:
                        logging.exception("suite %s failed", name)
                    suite = SuiteResult(
                        name=name,
                        error="{}: {}".format(type(exc).__name__, exc),
                    )
                    exit_code = 1
                suite.duration_ms = (time.perf_counter() - suite_started) * 1000.0
                report.suites[name] = suite
                report.runs.extend(suite.runs)
                if suite.error:
                    report.errors.append("{}: {}".format(name, suite.error))
                print(
                    "[bench] {} done in {:.2f}s (score: {})".format(
                        name,
                        suite.duration_ms / 1000.0,
                        "{:.1f}".format(suite.score) if suite.score is not None else "n/a",
                    ),
                    flush=True,
                )
        finally:
            harness.close()
    report.duration_ms = (time.perf_counter() - started) * 1000.0
    paths = write_reports(
        report,
        output_dir=config.output_dir,
        include_requests=config.include_requests,
        formats=config.output_formats,
    )
    summary = report.summary
    print("")
    overall = summary.get("overall_score")
    if overall is None:
        capability = summary.get("capability") or {}
        if capability.get("measured") is False:
            print("Overall: capability not measured (conformance only)")
        else:
            print("Overall: raw metrics (no aggregate score)")
    else:
        print("Overall: {:.1f}/100 ({})".format(overall, summary.get("grade", "F")))
    if paths.get("markdown"):
        print("Summary: {}".format(paths["markdown"]))
    if paths.get("json"):
        print("JSON:    {}".format(paths["json"]))
    if paths.get("csv"):
        print("CSV:     {}".format(paths["csv"]))
    if paths.get("jsonl"):
        print("Runs:    {}".format(paths["jsonl"]))
    if report.errors:
        print("Errors:", file=sys.stderr)
        for error in report.errors:
            print("  - {}".format(error), file=sys.stderr)

    if args.ci:
        ci_failures = []
        missing_suites = [
            name for name in SUITES if name not in report.suites
        ]
        if missing_suites:
            ci_failures.append(
                "missing suites: {}".format(", ".join(missing_suites))
            )
        errored_suites = sorted(
            name for name, suite in report.suites.items() if suite.error
        )
        if errored_suites:
            ci_failures.append(
                "suite errors: {}".format(", ".join(errored_suites))
            )
        gate_summary = summary.get("gate_summary") or {}
        if gate_summary.get("critical_failed", 0):
            ci_failures.append(
                "{} critical gate(s) failed".format(gate_summary["critical_failed"])
            )
        if gate_summary.get("critical_skipped", 0):
            ci_failures.append(
                "{} critical gate(s) not evaluated".format(gate_summary["critical_skipped"])
            )
        conformance = summary.get("conformance") or {}
        if conformance.get("status") == "fail":
            ci_failures.append("conformance failed")
        elif conformance.get("status") == "not_run":
            ci_failures.append("conformance not run")
        if ci_failures:
            print("CI gate failed:", file=sys.stderr)
            for item in ci_failures:
                print("  - {}".format(item), file=sys.stderr)
            exit_code = 1

    if args.fail_under is not None:
        score = summary.get("overall_score")
        if score is None:
            print(
                "CI gate failed: no capability score to compare with --fail-under",
                file=sys.stderr,
            )
            exit_code = 1
        elif float(score) < float(args.fail_under):
            print(
                "CI gate failed: capability score {:.2f} is below --fail-under {:.2f}".format(
                    float(score), float(args.fail_under)
                ),
                file=sys.stderr,
            )
            exit_code = 1

    if args.baseline:
        exit_code = _compare_baseline(
            summary,
            baseline_path=Path(args.baseline),
            max_regression=args.max_regression,
            exit_code=exit_code,
        )
    return exit_code


def _compare_baseline(
    summary: dict,
    *,
    baseline_path: Path,
    max_regression: Optional[float],
    exit_code: int,
) -> int:
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print("error: cannot read baseline {}: {}".format(baseline_path, exc), file=sys.stderr)
        return 2
    base_summary = baseline.get("summary") or {}
    base_score = base_summary.get("overall_score")
    current_score = summary.get("overall_score")
    print("")
    print(
        "Baseline: {} / 100 ({}) | Current: {} / 100 ({})".format(
            "—" if base_score is None else "{:.2f}".format(float(base_score)),
            base_summary.get("grade", "—"),
            "—" if current_score is None else "{:.2f}".format(float(current_score)),
            summary.get("grade", "—"),
        )
    )
    if base_score is None or current_score is None:
        print("Comparison: no aggregate capability score on one side; raw metrics only.")
        if max_regression is not None:
            print(
                "CI gate failed: --max-regression needs capability scores on both sides",
                file=sys.stderr,
            )
            return 1
        return exit_code
    delta = float(current_score) - float(base_score)
    print("Delta: {:+.2f} points".format(delta))
    if max_regression is not None and delta < -abs(float(max_regression)):
        print(
            "CI gate failed: capability regressed {:.2f} points (limit {:.2f})".format(
                -delta, abs(float(max_regression))
            ),
            file=sys.stderr,
        )
        return 1
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
