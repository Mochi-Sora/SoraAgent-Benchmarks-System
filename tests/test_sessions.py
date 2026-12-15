from __future__ import annotations

from pathlib import Path

from sora_bench.config import BenchConfig
from sora_bench.harness import BenchmarkHarness
from sora_bench.suites import run_suite
from sora_bench.suites.sessions import (
    SessionTurn,
    _all_absent_fold,
    _answer_ok,
    _semantic_present,
    _state_fact_text,
)


def _by_key(suite):
    return {item.key: item for item in suite.metrics}


def test_sessions_suite_persists_state_and_identity(tmp_path: Path):
    config = BenchConfig(
        suites=("sessions",),
        runs=1,
        output_dir=tmp_path / "out",
    )
    harness = BenchmarkHarness(config)
    try:
        suite = run_suite(harness, "sessions")
    finally:
        harness.close()
    metrics = _by_key(suite)
    assert suite.error == ""
    assert suite.score is not None and suite.score > 90.0
    assert metrics["session_turn_success"].value == 1.0
    assert metrics["session_state_continuity"].value == 1.0
    assert metrics["session_prompt_continuity"].value == 1.0
    assert metrics["session_identity_persistence"].value == 1.0
    runs = {run.scenario_id: run for run in suite.runs}
    assert len(runs) == 4
    assert all(run.passed for run in runs.values())
    assert "Seat: window" in runs["sessions/preference_identity"].metadata["identity_text"]
    assert (
        "Release status is approved"
        in runs["sessions/contradiction_update"].metadata["state_text"]
    )
    assert "blocked" not in runs["sessions/contradiction_update"].metadata["state_text"]


def test_sessions_accepts_equivalent_live_wording():
    state = (
        "## Goal\nTrack the deployment task; deployment window is Friday.\n\n"
        "## Current State\nDeployment window: Friday, 2026-11-13.\n\n"
        "## Next to do if prompted or approved to\nConfirm the window.\n"
    )
    assert _semantic_present(
        ("Deployment window is Friday",), _state_fact_text(state)
    )
    assert not _semantic_present(
        ("Deployment window is Friday",),
        _state_fact_text("## Goal\nDeployment window is Friday\n\n## Current State\nSession initialized.\n"),
    )
    assert _semantic_present(("Seat: window",), "- Preferred seat: window seat\n")
    assert _semantic_present(("Seat: window",), "- Seat preference: Window seat\n")
    assert _semantic_present(
        ("Release status is approved",),
        "## Current State\nRelease status: approved.\n",
    )
    assert _all_absent_fold(
        ("Release status: blocked",),
        "Release status: approved. This supersedes the earlier blocked status.\n",
    )
    turn = SessionTurn(
        task="Remember the preference.",
        final_answer="",
        answer_terms_any=("noted", "record", "prefer"),
    )
    assert _answer_ok(turn, "Got it — I'll record that as a lasting preference.")


def test_sessions_suite_records_turn_checks(tmp_path: Path):
    config = BenchConfig(
        suites=("sessions",),
        runs=1,
        output_dir=tmp_path / "out",
    )
    harness = BenchmarkHarness(config)
    try:
        suite = run_suite(harness, "sessions")
    finally:
        harness.close()
    for run in suite.runs:
        turns = run.evaluation["turns"]
        assert len(turns) == 2
        assert all(turn["checks"]["state_valid"] for turn in turns)
