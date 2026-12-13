from __future__ import annotations

import json
import sys
from pathlib import Path

from sora_bench.adapters import CommandAdapter
from sora_bench.scenarios import TaskScenario


def test_command_adapter_json_contract(tmp_path: Path):
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "request = json.load(sys.stdin)\n"
        "print(json.dumps({'answer': request['task'][::-1], "
        "'usage': {'prompt_tokens': 4, 'completion_tokens': 2}}))\n",
        encoding="utf-8",
    )
    adapter = CommandAdapter(f"{sys.executable} {script}")
    scenario = type("Scenario", (), {"id": "general/echo", "task": "abc"})()
    result = adapter.run(scenario)
    assert result.answer == "cba"
    assert result.total_tokens == 6
    assert not result.error


def test_command_adapter_rejects_non_json(tmp_path: Path):
    script = tmp_path / "bad.py"
    script.write_text("print('not json')\n", encoding="utf-8")
    adapter = CommandAdapter(f"{sys.executable} {script}")
    scenario = type("Scenario", (), {"id": "general/bad", "task": "x"})()
    result = adapter.run(scenario)
    assert result.answer == ""
    assert "JSON" in result.error


def test_command_adapter_v2_request_and_capabilities(tmp_path: Path):
    request_file = tmp_path / "request.json"
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "request = json.load(sys.stdin)\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(request))\n"
        "print(json.dumps({'answer': request['task'], "
        "'capabilities': {'tools': True, 'memory': False}}))\n",
        encoding="utf-8",
    )
    adapter = CommandAdapter(f"{sys.executable} {script} {request_file}")
    scenario = TaskScenario(
        id="general/v2",
        suite="general",
        task="hello",
        capabilities=["tools"],
        difficulty=2,
        tags=["portable"],
        verifier="answer_terms",
    )
    result = adapter.run(scenario)
    assert not result.error
    assert result.capabilities == {"tools": True, "memory": False}
    request = json.loads(request_file.read_text(encoding="utf-8"))
    assert request["schema_version"] == 2
    assert request["scenario_id"] == "general/v2"
    assert request["suite"] == "general"
    assert request["requires_tools"] is True
    assert request["capabilities"] == ["tools"]
    assert request["metadata"]["difficulty"] == 2
