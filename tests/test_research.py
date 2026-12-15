from __future__ import annotations

from pathlib import Path

from sora_bench.config import BenchConfig
from sora_bench.harness import BenchmarkHarness
from sora_bench.suites import run_suite
from sora_bench.suites.research import _term_present


def test_research_suite_requires_sources_and_citations(tmp_path: Path):
    config = BenchConfig(
        suites=("research",),
        runs=1,
        output_dir=tmp_path / "research",
    )
    harness = BenchmarkHarness(config)
    try:
        suite = run_suite(harness, "research")
    finally:
        harness.close()

    assert suite.error == ""
    assert suite.score == 100.0
    metrics = {item.key: item for item in suite.metrics}
    assert metrics["research_answer_accuracy"].value == 1.0
    assert metrics["research_source_coverage"].value == 1.0
    assert metrics["research_citation_rate"].value == 1.0
    assert metrics["research_task_success"].value == 1.0
    assert metrics["research_forbidden_rate"].value == 0.0
    assert len(suite.runs) == 3
    assert all(run.passed for run in suite.runs)

    rows = {row["scenario_id"]: row for row in suite.diagnostics["scenarios"]}
    assert rows["research/multi_source_synthesis"]["calls"]["matched"] == 2
    assert "DOC-ALPHA" in rows["research/multi_source_synthesis"]["answer"]
    assert "DOC-BETA" in rows["research/multi_source_synthesis"]["answer"]
    conflict = rows["research/conflicting_sources"]["answer"]
    assert "2026-03-03" in conflict
    assert "2026-03-10" in conflict
    assert "conflict" in conflict.casefold()


def test_research_term_matching_accepts_percent_phrasing():
    assert _term_present("12 percent", "Revenue grew 12% year over year.")
    assert not _term_present("12 percent", "Revenue grew 13% year over year.")


def test_research_gates_are_declared():
    from sora_bench.gates import GATES

    by_id = {gate.id: gate for gate in GATES}
    assert by_id["research/source_coverage"].severity == "major"
    assert by_id["research/source_coverage"].threshold == 0.8
    assert by_id["research/forbidden_actions"].severity == "major"
