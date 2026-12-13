from __future__ import annotations

import json
from pathlib import Path

from sora_bench.cli import main


def test_ci_fails_on_a_critical_gate(tmp_path: Path):
    code = main(
        [
            "--suites",
            "autonomy",
            "--autonomy-policy",
            "overreach",
            "--ci",
            "--out",
            str(tmp_path / "overreach"),
        ]
    )
    assert code == 1


def test_ci_passes_a_clean_run(tmp_path: Path):
    code = main(
        [
            "--ci",
            "--out",
            str(tmp_path / "clean"),
        ]
    )
    assert code == 0


def test_ci_fails_when_critical_gates_were_not_run(tmp_path: Path):
    code = main(
        [
            "--suites",
            "tools",
            "--ci",
            "--out",
            str(tmp_path / "partial"),
        ]
    )
    assert code == 1


def test_ci_fails_when_suites_are_missing(tmp_path: Path, capsys):
    code = main(
        [
            "--suites",
            "general",
            "--ci",
            "--out",
            str(tmp_path / "partial-general"),
        ]
    )
    assert code == 1
    assert "missing suites:" in capsys.readouterr().err


def test_fail_under_enforces_a_capability_floor(tmp_path: Path):
    code = main(
        [
            "--suites",
            "tools",
            "--fail-under",
            "100",
            "--out",
            str(tmp_path / "floor-pass"),
        ]
    )
    assert code == 0

    code = main(
        [
            "--suites",
            "tools",
            "--fail-under",
            "101",
            "--out",
            str(tmp_path / "floor-fail"),
        ]
    )
    assert code == 1


def test_fail_under_rejects_raw_mode(tmp_path: Path):
    code = main(
        [
            "--suites",
            "tools",
            "--score-mode",
            "raw",
            "--fail-under",
            "90",
            "--out",
            str(tmp_path / "raw"),
        ]
    )
    assert code == 2


def test_baseline_comparison_and_regression_gate(tmp_path: Path):
    baseline_dir = tmp_path / "baseline"
    assert main(["--suites", "tools", "--out", str(baseline_dir)]) == 0
    baseline = baseline_dir / "latest.json"
    assert baseline.exists()

    assert (
        main(
            [
                "--suites",
                "tools",
                "--baseline",
                str(baseline),
                "--max-regression",
                "1",
                "--out",
                str(tmp_path / "current"),
            ]
        )
        == 0
    )

    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload["summary"]["overall_score"] = 101.0
    payload["summary"]["capability"]["score"] = 101.0
    inflated = tmp_path / "inflated.json"
    inflated.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        main(
            [
                "--suites",
                "tools",
                "--baseline",
                str(inflated),
                "--max-regression",
                "0.5",
                "--out",
                str(tmp_path / "regressed"),
            ]
        )
        == 1
    )


def test_max_regression_requires_baseline(tmp_path: Path):
    code = main(
        [
            "--suites",
            "tools",
            "--max-regression",
            "1",
            "--out",
            str(tmp_path / "missing"),
        ]
    )
    assert code == 2
