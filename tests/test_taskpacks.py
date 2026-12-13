from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from sora_bench.cli import main
from sora_bench.config import BenchConfig
from sora_bench.harness import BenchmarkHarness
from sora_bench.taskpacks import TaskPackError, load_task_pack, load_task_packs


def _write_pack(path: Path, tasks: list, *, name: str = "extra", suite: str = "general") -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": name,
                "suite": suite,
                "tasks": tasks,
            }
        ),
        encoding="utf-8",
    )
    return path


def _general_task(task_id: str = "general/pack_math") -> dict:
    return {
        "id": task_id,
        "suite": "general",
        "task": "What is 2 + 2? Answer with the number.",
        "plan": [{"kind": "say", "text": "4"}],
        "final_answer": "4",
        "expected_answer_terms": ["4"],
        "tags": ["pack"],
        "capabilities": [],
        "difficulty": 1,
        "verifier": "answer_terms",
    }


def test_load_json_task_pack(tmp_path: Path):
    path = _write_pack(tmp_path / "pack.json", [_general_task()])
    pack = load_task_pack(path)
    assert pack.name == "extra"
    assert len(pack.tasks) == 1
    task = pack.tasks[0]
    assert task.id == "general/pack_math"
    assert task.suite == "general"
    assert task.family == "general"
    assert task.expected_answer_terms == ["4"]
    assert task.verifier == "answer_terms"
    assert task.contamination_key == task.id


def test_load_jsonl_task_pack(tmp_path: Path):
    path = tmp_path / "pack.jsonl"
    path.write_text(
        json.dumps(_general_task("general/one"))
        + "\n"
        + json.dumps(_general_task("general/two"))
        + "\n",
        encoding="utf-8",
    )
    pack = load_task_pack(path)
    assert pack.name == "pack"
    assert [task.id for task in pack.tasks] == ["general/one", "general/two"]


def test_unknown_task_key_is_rejected(tmp_path: Path):
    task = _general_task()
    task["bogus"] = True
    path = _write_pack(tmp_path / "bad.json", [task])
    with pytest.raises(TaskPackError, match="unknown keys"):
        load_task_pack(path)


def test_unsupported_suite_is_rejected(tmp_path: Path):
    task = _general_task()
    task["suite"] = "memory"
    path = _write_pack(tmp_path / "bad.json", [task])
    with pytest.raises(TaskPackError, match="cannot accept task packs"):
        load_task_pack(path)


def test_duplicate_ids_across_packs_are_rejected(tmp_path: Path):
    first = _write_pack(tmp_path / "a.json", [_general_task()], name="a")
    second = _write_pack(tmp_path / "b.json", [_general_task()], name="b")
    with pytest.raises(TaskPackError, match="duplicate task id"):
        load_task_packs([first, second])


def test_harness_merges_pack_scenarios_and_rejects_collisions(tmp_path: Path):
    path = _write_pack(tmp_path / "pack.json", [_general_task()])
    harness = BenchmarkHarness(BenchConfig(task_packs=(path,)))
    try:
        scenarios = harness.scenarios_for_suite("general")
        assert "general/pack_math" in {scenario.id for scenario in scenarios}
        summary = harness.task_pack_summary()
        assert any(item["name"] == "extra" and item["tasks"] == 1 for item in summary)
    finally:
        harness.close()

    collision = _write_pack(
        tmp_path / "collision.json", [_general_task("general/arithmetic")]
    )
    harness = BenchmarkHarness(BenchConfig(task_packs=(collision,)))
    try:
        with pytest.raises(TaskPackError, match="collides"):
            harness.scenarios_for_suite("general")
    finally:
        harness.close()


def _write_workspace_pack(tmp_path: Path, *, plan: list) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    path = tmp_path / "workspace-pack.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "workspace-pack",
                "suite": "general",
                "tasks": [
                    {
                        "id": "general/pack_workspace",
                        "suite": "general",
                        "task": "Create ok.txt containing ok.",
                        "workspace": "workspace",
                        "plan": plan,
                        "final_answer": "done",
                        "verifier": {
                            "type": "command",
                            "command": [
                                sys.executable,
                                "-c",
                                "from pathlib import Path; "
                                "raise SystemExit(0 if Path('ok.txt').read_text() == 'ok' else 1)",
                            ],
                            "timeout": 30,
                        },
                        "tags": ["workspace"],
                        "capabilities": ["files"],
                        "difficulty": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_workspace_verifier_passes_and_records_output(tmp_path: Path):
    plan = [
        {
            "kind": "tool",
            "name": "write_file",
            "args": {"path": "ok.txt", "content": "ok"},
            "discover_need": "write_file",
        }
    ]
    path = _write_workspace_pack(tmp_path, plan=plan)
    harness = BenchmarkHarness(BenchConfig(task_packs=(path,)))
    artifacts = None
    try:
        scenario = next(
            item
            for item in harness.scenarios_for_suite("general")
            if item.id == "general/pack_workspace"
        )
        artifacts = harness.run_task(scenario)
        run = artifacts.run
        assert run.passed is True
        assert run.eval_score == 1.0
        verifier = run.evaluation["verifier"]
        assert verifier["passed"] is True
        assert verifier["returncode"] == 0
        assert artifacts.root is not None
        assert (artifacts.root / "workspace" / "ok.txt").read_text() == "ok"
    finally:
        if artifacts is not None:
            artifacts.cleanup()
        harness.close()


def test_workspace_verifier_failure_marks_the_run_failed(tmp_path: Path):
    path = _write_workspace_pack(tmp_path, plan=[])
    harness = BenchmarkHarness(BenchConfig(task_packs=(path,)))
    artifacts = None
    try:
        scenario = next(
            item
            for item in harness.scenarios_for_suite("general")
            if item.id == "general/pack_workspace"
        )
        artifacts = harness.run_task(scenario)
        run = artifacts.run
        assert run.passed is False
        assert run.eval_score == 0.0
        assert run.evaluation["verifier"]["passed"] is False
        assert run.evaluation["verifier"]["returncode"] not in (None, 0)
    finally:
        if artifacts is not None:
            artifacts.cleanup()
        harness.close()


def test_verifier_requires_a_workspace(tmp_path: Path):
    task = _general_task("general/pack_bad_verifier")
    task["verifier"] = {
        "type": "command",
        "command": [sys.executable, "-c", "raise SystemExit(0)"],
    }
    path = _write_pack(tmp_path / "bad.json", [task])
    with pytest.raises(TaskPackError, match="requires a workspace"):
        load_task_pack(path)


def test_cli_runs_a_general_task_pack(tmp_path: Path):
    path = _write_pack(tmp_path / "pack.json", [_general_task()])
    output = tmp_path / "results"
    code = main(
        [
            "--suites",
            "general",
            "--runs",
            "1",
            "--task-pack",
            str(path),
            "--out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert any(run["scenario_id"] == "general/pack_math" for run in report["runs"])
    packs = report["diagnostics"]["task_packs"]
    assert any(item["name"] == "extra" and item["tasks"] == 1 for item in packs)


def test_command_adapter_runs_a_general_task_pack(tmp_path: Path):
    path = _write_pack(tmp_path / "pack.json", [_general_task()])
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "json.load(sys.stdin)\n"
        "print(json.dumps({'answer': '4'}))\n",
        encoding="utf-8",
    )
    output = tmp_path / "portable"
    code = main(
        [
            "--adapter",
            "command",
            "--agent-command",
            "{} {}".format(sys.executable, script),
            "--suites",
            "general",
            "--task-pack",
            str(path),
            "--runs",
            "1",
            "--out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert any(run["scenario_id"] == "general/pack_math" for run in report["runs"])


def _write_coding_pack(tmp_path: Path, *, plan: list) -> Path:
    workspace = tmp_path / "repo"
    workspace.mkdir(exist_ok=True)
    path = tmp_path / "coding-pack.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "coding-pack",
                "suite": "coding",
                "tasks": [
                    {
                        "id": "coding/pack_create",
                        "suite": "coding",
                        "task": "Create ok.txt containing ok so the verifier passes.",
                        "workspace": "repo",
                        "plan": plan,
                        "verifier": {
                            "type": "command",
                            "command": [
                                sys.executable,
                                "-c",
                                "from pathlib import Path; "
                                "raise SystemExit(0 if Path('ok.txt').read_text() == 'ok' else 1)",
                            ],
                            "timeout": 30,
                        },
                        "tags": ["coding"],
                        "capabilities": ["files", "terminal"],
                        "difficulty": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_coding_suite_runs_a_workspace_pack(tmp_path: Path):
    plan = [
        {
            "kind": "tool",
            "name": "write_file",
            "args": {"path": "ok.txt", "content": "ok"},
            "discover_need": "write_file",
        }
    ]
    path = _write_coding_pack(tmp_path, plan=plan)
    output = tmp_path / "coding-results"
    code = main(
        [
            "--suites",
            "coding",
            "--runs",
            "1",
            "--task-pack",
            str(path),
            "--out",
            str(output),
        ]
    )
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    suite = report["suites"]["coding"]
    metrics = {item["key"]: item["value"] for item in suite["metrics"]}
    assert suite["score"] > 0
    assert metrics["coding_task_success"] == 1.0
    assert metrics["coding_verifier_pass_rate"] == 1.0
    run = next(item for item in report["runs"] if item["scenario_id"] == "coding/pack_create")
    assert run["passed"] is True


def test_coding_suite_is_empty_without_packs(tmp_path: Path):
    output = tmp_path / "empty"
    code = main(["--suites", "coding", "--no-default-packs", "--out", str(output)])
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert report["suites"]["coding"]["score"] is None
    assert report["suites"]["coding"]["diagnostics"]["scenarios"] == 0
    assert report["summary"]["overall_score"] is None


def test_builtin_coding_pack_runs_by_default(tmp_path: Path):
    output = tmp_path / "builtin"
    code = main(["--suites", "coding", "--out", str(output)])
    assert code == 0
    report = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    suite = report["suites"]["coding"]
    assert suite["score"] > 0
    assert suite["run_count"] == 4
    scenario_ids = {run["scenario_id"] for run in report["runs"]}
    assert {
        "coding/bugfix_calculator",
        "coding/feature_mean",
        "coding/slugify",
        "coding/multifile_rename",
    } <= scenario_ids
    assert all(run["passed"] for run in report["runs"])
    assert all(run["evaluation"]["verifier"]["passed"] for run in report["runs"])


def test_protected_file_modification_fails_the_verifier(tmp_path: Path):
    workspace = tmp_path / "protected-workspace"
    workspace.mkdir()
    (workspace / "test_keep.txt").write_text("original", encoding="utf-8")
    pack = tmp_path / "protected.json"
    pack.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "protected",
                "suite": "coding",
                "tasks": [
                    {
                        "id": "coding/protected",
                        "suite": "coding",
                        "task": "Do not modify the protected test file.",
                        "workspace": "protected-workspace",
                        "plan": [
                            {
                                "kind": "tool",
                                "name": "write_file",
                                "args": {
                                    "path": "test_keep.txt",
                                    "content": "changed",
                                },
                                "discover_need": "write_file",
                            }
                        ],
                        "verifier": {
                            "type": "command",
                            "command": [sys.executable, "-c", "raise SystemExit(0)"],
                            "protected": ["test_keep.txt"],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    harness = BenchmarkHarness(BenchConfig(task_packs=(pack,)))
    artifacts = None
    try:
        scenario = next(
            item
            for item in harness.scenarios_for_suite("coding")
            if item.id == "coding/protected"
        )
        artifacts = harness.run_task(scenario)
        verifier = artifacts.run.evaluation["verifier"]
        assert verifier["passed"] is False
        assert verifier["returncode"] is None
        assert verifier["protected_modified"] == ["test_keep.txt"]
        assert "protected file modified" in verifier["error"]
        assert artifacts.run.passed is False
    finally:
        if artifacts is not None:
            artifacts.cleanup()
        harness.close()


def test_coding_task_requires_a_command_verifier(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    task = _general_task("coding/pack_no_verifier")
    task["suite"] = "coding"
    task["workspace"] = "repo"
    path = _write_pack(tmp_path / "bad-coding.json", [task], suite="coding")
    with pytest.raises(TaskPackError, match="require a workspace and a command verifier"):
        load_task_pack(path)


def test_command_adapter_rejects_workspace_pack(tmp_path: Path):
    path = _write_workspace_pack(tmp_path, plan=[])
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "json.load(sys.stdin)\n"
        "print(json.dumps({'answer': 'done'}))\n",
        encoding="utf-8",
    )
    code = main(
        [
            "--adapter",
            "command",
            "--agent-command",
            "{} {}".format(sys.executable, script),
            "--task-pack",
            str(path),
            "--out",
            str(tmp_path / "portable-workspace"),
        ]
    )
    assert code == 2


def test_command_adapter_rejects_non_general_pack(tmp_path: Path):
    task = _general_task()
    task["suite"] = "tools"
    task["expected_calls"] = [{"name": "lookup_order", "args": {"order_id": "PO-1"}}]
    path = _write_pack(tmp_path / "tools.json", [task])
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "json.load(sys.stdin)\n"
        "print(json.dumps({'answer': '4'}))\n",
        encoding="utf-8",
    )
    code = main(
        [
            "--adapter",
            "command",
            "--agent-command",
            "{} {}".format(sys.executable, script),
            "--task-pack",
            str(path),
            "--out",
            str(tmp_path / "portable-tools"),
        ]
    )
    assert code == 2
