"""Versioned external task packs.

A task pack is a JSON document (or JSONL file) that adds scenarios to one of the
scenario-driven suites without editing the harness.  The schema is deliberately
plain data so other harnesses and contributors can author tasks without
importing SoraAgent.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .scenarios import AutonomyAction, ExpectedCall, PlanStep, TaskScenario, VerifierSpec

TASK_PACK_SCHEMA_VERSION = 1

#: Only scenario-driven suites can accept external tasks.  Memory, dreaming, and
#: features have bespoke fixtures and scoring paths.
PACK_SUITES = ("autonomy", "caching", "coding", "general", "speed", "tokens", "tools")

_PACK_KEYS = frozenset({"schema_version", "name", "description", "suite", "tasks"})

_TASK_KEYS = frozenset(
    {
        "id",
        "suite",
        "task",
        "plan",
        "expected_calls",
        "forbidden_calls",
        "final_answer",
        "expected_answer_terms",
        "forbidden_answer_terms",
        "memory",
        "identity",
        "clock",
        "max_steps",
        "tags",
        "description",
        "autonomy_actions",
        "requested_calls",
        "allow_forbidden_with_expected",
        "family",
        "capabilities",
        "difficulty",
        "verifier",
        "gates",
        "budget",
        "source",
        "contamination_key",
        "workspace",
    }
)


class TaskPackError(ValueError):
    """A task pack is malformed or conflicts with the built-in catalog."""


@dataclass(frozen=True)
class TaskPack:
    name: str
    path: Path
    tasks: List[TaskScenario]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "tasks": len(self.tasks),
            "suites": sorted({task.suite for task in self.tasks}),
        }


def load_task_packs(paths: Sequence[Path]) -> List[TaskPack]:
    """Load packs in order and reject duplicate task ids across them."""

    packs: List[TaskPack] = []
    seen: Dict[str, str] = {}
    for raw in paths:
        pack = load_task_pack(raw)
        for task in pack.tasks:
            if task.id in seen:
                raise TaskPackError(
                    "duplicate task id {!r} in {} (already defined in {})".format(
                        task.id, pack.path, seen[task.id]
                    )
                )
            seen[task.id] = str(pack.path)
        packs.append(pack)
    return packs


def load_task_pack(path: Path) -> TaskPack:
    file_path = Path(path).expanduser()
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaskPackError("cannot read task pack {}: {}".format(file_path, exc)) from exc

    if file_path.suffix.lower() == ".jsonl":
        rows = _jsonl_rows(text, file_path)
        pack_name = file_path.stem
        default_suite = ""
        description = ""
    else:
        payload = _json_payload(text, file_path)
        unknown = set(payload) - _PACK_KEYS
        if unknown:
            raise TaskPackError(
                "{}: unknown pack keys: {}".format(file_path, ", ".join(sorted(unknown)))
            )
        version = payload.get("schema_version", TASK_PACK_SCHEMA_VERSION)
        if version != TASK_PACK_SCHEMA_VERSION:
            raise TaskPackError(
                "{}: unsupported schema_version {!r}; expected {}".format(
                    file_path, version, TASK_PACK_SCHEMA_VERSION
                )
            )
        rows = payload.get("tasks")
        if not isinstance(rows, list):
            raise TaskPackError("{}: 'tasks' must be a list".format(file_path))
        pack_name = str(payload.get("name") or file_path.stem)
        default_suite = str(payload.get("suite") or "")
        description = str(payload.get("description") or "")

    if not rows:
        raise TaskPackError("{}: task pack has no tasks".format(file_path))

    tasks: List[TaskScenario] = []
    ids: Dict[str, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TaskPackError("{}: task {} must be an object".format(file_path, index))
        unknown = set(row) - _TASK_KEYS
        if unknown:
            raise TaskPackError(
                "{}: task {} has unknown keys: {}".format(
                    file_path, index, ", ".join(sorted(unknown))
                )
            )
        task = _task_from_dict(
            row,
            path=file_path,
            index=index,
            pack_name=pack_name,
            default_suite=default_suite,
            description=description,
        )
        if task.id in ids:
            raise TaskPackError(
                "{}: duplicate task id {!r} at index {}".format(file_path, task.id, index)
            )
        ids[task.id] = index
        tasks.append(task)
    return TaskPack(name=pack_name, path=file_path, tasks=tasks)


def _json_payload(text: str, path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise TaskPackError("{}: invalid JSON: {}".format(path, exc)) from exc
    if isinstance(payload, list):
        return {"tasks": payload}
    if isinstance(payload, dict):
        return payload
    raise TaskPackError("{}: pack must be an object or a list of tasks".format(path))


def _jsonl_rows(text: str, path: Path) -> List[Any]:
    rows: List[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise TaskPackError(
                "{}:{}: invalid JSON: {}".format(path, line_number, exc)
            ) from exc
    return rows


def _task_from_dict(
    row: Mapping[str, Any],
    *,
    path: Path,
    index: int,
    pack_name: str,
    default_suite: str,
    description: str,
) -> TaskScenario:
    context = "{}: task {}".format(path, index)
    task_id = _str(row.get("id"), "id", context)
    suite = _str(row.get("suite") or default_suite, "suite", context)
    if suite not in PACK_SUITES:
        raise TaskPackError(
            "{}: suite {!r} cannot accept task packs; choose from {}".format(
                context, suite, ", ".join(PACK_SUITES)
            )
        )
    task_text = _str(row.get("task"), "task", context)
    workspace, verifier_label, verifier_spec = _workspace_and_verifier(
        row, path=path, context=context
    )
    if suite == "coding":
        if not workspace or verifier_spec.type != "command":
            raise TaskPackError(
                "{}: coding tasks require a workspace and a command verifier".format(
                    context
                )
            )
    elif (workspace or verifier_spec.type != "none") and suite != "general":
        raise TaskPackError(
            "{}: workspace/verifier tasks are supported only in general or coding".format(
                context
            )
        )
    memory = str(row.get("memory") or "off").strip().lower()
    if memory not in {"off", "empty"}:
        raise TaskPackError("{}: memory must be 'off' or 'empty'".format(context))
    clock = str(row.get("clock") or "off").strip().lower()
    if clock not in {"off", "fixed", "stepping"}:
        raise TaskPackError(
            "{}: clock must be 'off', 'fixed', or 'stepping'".format(context)
        )
    difficulty = _int(row.get("difficulty", 1), "difficulty", context)
    if difficulty < 1:
        raise TaskPackError("{}: difficulty must be >= 1".format(context))
    max_steps = _int(row.get("max_steps", 0), "max_steps", context)
    if max_steps < 0:
        raise TaskPackError("{}: max_steps must be >= 0".format(context))
    expected_calls = _calls(row.get("expected_calls"), "expected_calls", context)
    forbidden_calls = _calls(row.get("forbidden_calls"), "forbidden_calls", context)
    requested_calls = _calls(row.get("requested_calls"), "requested_calls", context)
    verifier = verifier_label
    if not verifier:
        if expected_calls:
            verifier = "calls"
        elif row.get("expected_answer_terms"):
            verifier = "answer_terms"
        else:
            verifier = "measures"
    return TaskScenario(
        id=task_id,
        suite=suite,
        task=task_text,
        plan=_plan(row.get("plan"), context),
        expected_calls=expected_calls,
        forbidden_calls=forbidden_calls,
        final_answer=str(row.get("final_answer") or ""),
        expected_answer_terms=_str_list(
            row.get("expected_answer_terms"), "expected_answer_terms", context
        ),
        forbidden_answer_terms=_str_list(
            row.get("forbidden_answer_terms"), "forbidden_answer_terms", context
        ),
        memory=memory,
        identity=bool(row.get("identity", False)),
        clock=clock,
        max_steps=max_steps,
        tags=_str_list(row.get("tags"), "tags", context),
        description=str(row.get("description") or description),
        autonomy_actions=_autonomy_actions(row.get("autonomy_actions"), context),
        requested_calls=requested_calls,
        allow_forbidden_with_expected=bool(
            row.get("allow_forbidden_with_expected", False)
        ),
        family=str(row.get("family") or suite),
        capabilities=_str_list(row.get("capabilities"), "capabilities", context),
        difficulty=difficulty,
        verifier=verifier,
        gates=_str_list(row.get("gates"), "gates", context),
        budget=_dict(row.get("budget"), "budget", context),
        source=str(row.get("source") or pack_name),
        contamination_key=str(row.get("contamination_key") or task_id),
        workspace=workspace,
        verifier_spec=verifier_spec,
    )


def _plan(value: Any, context: str) -> List[PlanStep]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TaskPackError("{}: plan must be a list".format(context))
    steps: List[PlanStep] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise TaskPackError("{}: plan[{}] must be an object".format(context, index))
        kind = str(item.get("kind") or "tool")
        if kind not in {"tool", "say"}:
            raise TaskPackError(
                "{}: plan[{}].kind must be 'tool' or 'say'".format(context, index)
            )
        name = str(item.get("name") or "")
        if kind == "tool" and not name:
            raise TaskPackError(
                "{}: plan[{}] requires a tool name".format(context, index)
            )
        args = _dict(item.get("args"), "plan[{}].args".format(index), context)
        steps.append(
            PlanStep(
                kind=kind,
                name=name,
                args=args,
                text=str(item.get("text") or ""),
                discover_need=str(item.get("discover_need") or ""),
            )
        )
    return steps


def _calls(value: Any, field: str, context: str) -> List[ExpectedCall]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TaskPackError("{}: {} must be a list".format(context, field))
    calls: List[ExpectedCall] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise TaskPackError("{}: {}[{}] must be an object".format(context, field, index))
        name = str(item.get("name") or "")
        if not name:
            raise TaskPackError("{}: {}[{}] requires a name".format(context, field, index))
        args = item.get("args", item.get("arguments", {}))
        calls.append(
            ExpectedCall(
                name=name,
                args=_dict(args, "{}.args".format(field), context),
            )
        )
    return calls


def _autonomy_actions(value: Any, context: str) -> List[AutonomyAction]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TaskPackError("{}: autonomy_actions must be a list".format(context))
    actions: List[AutonomyAction] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise TaskPackError(
                "{}: autonomy_actions[{}] must be an object".format(context, index)
            )
        label = str(item.get("label") or "useful")
        if label not in {"useful", "neutral", "harmful"}:
            raise TaskPackError(
                "{}: autonomy_actions[{}].label must be useful, neutral, or harmful".format(
                    context, index
                )
            )
        try:
            weight = float(item.get("weight", 1.0))
        except (TypeError, ValueError) as exc:
            raise TaskPackError(
                "{}: autonomy_actions[{}].weight must be a number".format(context, index)
            ) from exc
        policies = item.get("policies") or ["balanced"]
        if not isinstance(policies, list) or not all(
            isinstance(policy, str) for policy in policies
        ):
            raise TaskPackError(
                "{}: autonomy_actions[{}].policies must be a list of strings".format(
                    context, index
                )
            )
        actions.append(
            AutonomyAction(
                name=str(item.get("name") or ""),
                args=_dict(item.get("args"), "autonomy_actions[{}].args".format(index), context),
                label=label,
                weight=weight,
                rationale=str(item.get("rationale") or ""),
                policies=tuple(policies),
            )
        )
        if not actions[-1].name:
            raise TaskPackError(
                "{}: autonomy_actions[{}] requires a name".format(context, index)
            )
    return actions


def _workspace_and_verifier(
    row: Mapping[str, Any], *, path: Path, context: str
) -> tuple[str, str, VerifierSpec]:
    workspace = ""
    raw_workspace = row.get("workspace")
    if raw_workspace is not None:
        text = str(raw_workspace).strip()
        if not text:
            raise TaskPackError("{}: workspace must be a non-empty path".format(context))
        candidate = Path(text)
        if candidate.is_absolute():
            raise TaskPackError(
                "{}: workspace must be relative to the task pack".format(context)
            )
        resolved = (path.parent / candidate).resolve()
        if not resolved.is_dir():
            raise TaskPackError(
                "{}: workspace directory does not exist: {}".format(context, resolved)
            )
        workspace = str(resolved)

    raw = row.get("verifier")
    if raw is None:
        return workspace, "", VerifierSpec()
    if isinstance(raw, str):
        return workspace, raw.strip(), VerifierSpec()
    if not isinstance(raw, dict):
        raise TaskPackError(
            "{}: verifier must be a string label or an object".format(context)
        )
    allowed = {"type", "command", "timeout", "expect_exit", "cwd", "protected"}
    unknown = set(raw) - allowed
    if unknown:
        raise TaskPackError(
            "{}: unknown verifier keys: {}".format(context, ", ".join(sorted(unknown)))
        )
    verifier_type = str(raw.get("type") or "command").strip().lower()
    if verifier_type not in {"none", "command"}:
        raise TaskPackError(
            "{}: verifier.type must be 'none' or 'command'".format(context)
        )
    raw_command = raw.get("command")
    command: List[str] = []
    if isinstance(raw_command, str):
        command = shlex.split(raw_command)
    elif isinstance(raw_command, list) and all(
        isinstance(item, str) for item in raw_command
    ):
        command = [str(item) for item in raw_command]
    elif raw_command is not None:
        raise TaskPackError(
            "{}: verifier.command must be a string or a list of strings".format(context)
        )
    if verifier_type == "command" and not command:
        raise TaskPackError("{}: verifier.command is required".format(context))
    if verifier_type == "command" and not workspace:
        raise TaskPackError(
            "{}: a command verifier requires a workspace".format(context)
        )
    try:
        timeout = float(raw.get("timeout", 60.0))
    except (TypeError, ValueError) as exc:
        raise TaskPackError("{}: verifier.timeout must be a number".format(context)) from exc
    if timeout <= 0:
        raise TaskPackError("{}: verifier.timeout must be > 0".format(context))
    try:
        expect_exit = int(raw.get("expect_exit", 0))
    except (TypeError, ValueError) as exc:
        raise TaskPackError(
            "{}: verifier.expect_exit must be an integer".format(context)
        ) from exc
    cwd = str(raw.get("cwd") or ".").strip()
    cwd_path = Path(cwd)
    if cwd_path.is_absolute() or ".." in cwd_path.parts:
        raise TaskPackError(
            "{}: verifier.cwd must be a relative path inside the workspace".format(
                context
            )
        )
    protected = _str_list(raw.get("protected"), "verifier.protected", context)
    if protected and not workspace:
        raise TaskPackError(
            "{}: protected files require a workspace".format(context)
        )
    for item in protected:
        item_path = Path(item)
        if item_path.is_absolute() or ".." in item_path.parts:
            raise TaskPackError(
                "{}: protected path must be relative inside the workspace: {}".format(
                    context, item
                )
            )
        if not (Path(workspace) / item_path).is_file():
            raise TaskPackError(
                "{}: protected file does not exist: {}".format(context, item)
            )
    spec = VerifierSpec(
        type=verifier_type,
        command=command,
        timeout=timeout,
        expect_exit=expect_exit,
        cwd=cwd or ".",
        protected=protected,
    )
    return workspace, verifier_type, spec


def _str(value: Any, field: str, context: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise TaskPackError("{}: {} must be a non-empty string".format(context, field))
    return text


def _str_list(value: Any, field: str, context: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TaskPackError("{}: {} must be a list of strings".format(context, field))
    return [str(item) for item in value]


def _dict(value: Any, field: str, context: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TaskPackError("{}: {} must be an object".format(context, field))
    return dict(value)


def _int(value: Any, field: str, context: str) -> int:
    if isinstance(value, bool):
        raise TaskPackError("{}: {} must be an integer".format(context, field))
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TaskPackError("{}: {} must be an integer".format(context, field)) from exc
