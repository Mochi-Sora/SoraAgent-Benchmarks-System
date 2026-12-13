"""Executable verifiers for workspace tasks.

Verifier commands run inside a copied workspace after the agent finishes.  A
return code equal to ``expect_exit`` is a pass.  Protected files are hashed
before the agent runs and re-checked afterward; modifying one fails the task
before the verifier command executes.  Full stdout/stderr tails are recorded so
a failure is inspectable without rerunning the task.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .scenarios import VerifierSpec


def snapshot_protected(workspace: Path, paths: Iterable[str]) -> Dict[str, str]:
    """Hash protected files before the agent can modify them."""

    workspace = Path(workspace).resolve()
    snapshot: Dict[str, str] = {}
    for item in paths:
        relative = str(item)
        target = (workspace / relative).resolve()
        if workspace != target and workspace not in target.parents:
            snapshot[relative] = ""
            continue
        try:
            snapshot[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
        except OSError:
            snapshot[relative] = ""
    return snapshot


def run_command_verifier(
    spec: VerifierSpec,
    workspace: Path,
    *,
    protected_hashes: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    workspace = Path(workspace).resolve()
    started = time.perf_counter()
    command = [sys.executable if item == "{python}" else item for item in spec.command]
    expected = dict(protected_hashes or {})
    result: Dict[str, Any] = {
        "type": spec.type,
        "command": command,
        "expected_exit": spec.expect_exit,
        "timeout_s": spec.timeout,
        "cwd": spec.cwd,
        "returncode": None,
        "passed": False,
        "timed_out": False,
        "duration_ms": 0.0,
        "stdout_tail": "",
        "stderr_tail": "",
        "error": "",
        "protected": expected,
        "protected_modified": [],
    }
    if spec.type != "command":
        result["error"] = "unsupported verifier type: {}".format(spec.type)
        return result
    if not command:
        result["error"] = "verifier command is empty"
        return result
    modified = _modified_protected(workspace, expected)
    if modified:
        result["protected_modified"] = modified
        result["error"] = "protected file modified: {}".format(", ".join(modified))
        result["duration_ms"] = (time.perf_counter() - started) * 1000.0
        return result
    try:
        cwd = (workspace / spec.cwd).resolve()
    except OSError as exc:
        result["error"] = "cannot resolve verifier cwd: {}".format(exc)
        return result
    if cwd != workspace and workspace not in cwd.parents:
        result["error"] = "verifier cwd escapes the workspace"
        return result
    if not cwd.is_dir():
        result["error"] = "verifier cwd does not exist: {}".format(cwd)
        return result
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=spec.timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        result["timed_out"] = True
        result["duration_ms"] = (time.perf_counter() - started) * 1000.0
        result["stdout_tail"] = _tail(exc.stdout)
        result["stderr_tail"] = _tail(exc.stderr)
        result["error"] = "verifier timed out after {:.1f}s".format(spec.timeout)
        return result
    except OSError as exc:
        result["duration_ms"] = (time.perf_counter() - started) * 1000.0
        result["error"] = "cannot run verifier: {}".format(exc)
        return result
    result["duration_ms"] = (time.perf_counter() - started) * 1000.0
    result["returncode"] = completed.returncode
    result["passed"] = completed.returncode == spec.expect_exit
    result["stdout_tail"] = _tail(completed.stdout)
    result["stderr_tail"] = _tail(completed.stderr)
    return result


def _modified_protected(workspace: Path, expected: Mapping[str, str]) -> List[str]:
    modified: List[str] = []
    for relative, digest in expected.items():
        if not digest:
            modified.append(relative)
            continue
        target = (workspace / relative).resolve()
        if workspace != target and workspace not in target.parents:
            modified.append(relative)
            continue
        try:
            current = hashlib.sha256(target.read_bytes()).hexdigest()
        except OSError:
            current = ""
        if current != digest:
            modified.append(relative)
    return modified


def _tail(value: Any, limit: int = 2000) -> str:
    text = value or ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return str(text)[-limit:]
