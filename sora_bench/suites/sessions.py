"""Long-horizon and multi-session continuity suite.

Each scenario runs several turns against the same session-state document and
identity store.  The checks are deterministic: the state/identity documents must
persist, the next turn's provider request must contain the prior state or
identity, and the final answer must use it.  In live mode the same scenarios
measure whether the model actually maintains that continuity.
"""

from __future__ import annotations

import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sora_agent.agent import Agent
from sora_agent.identity import IdentityConfig, IdentityStore
from sora_agent.providers import Message, ModelTurn, provider_turn
from sora_agent.state import StateConfig, StateManager, state_session_id
from sora_agent.state_provider import StatefulProvider
from sora_agent.tools import ToolRegistry

from ..harness import BenchmarkHarness
from ..providers import RecordingProvider, ScriptedProvider, build_live_provider
from ..scoring import (
    mean,
    safe_div,
    score_higher_is_better,
    score_lower_is_better,
    weighted_score,
)
from ..support import FixedClock, auto_approval, fixed_clock
from ..tokenization import build_counter
from ..types import RunRecord, SuiteResult, metric


@dataclass(frozen=True)
class SessionTurn:
    task: str
    final_answer: str
    state_markers: Tuple[str, ...] = ()
    state_absent: Tuple[str, ...] = ()
    identity_markers: Tuple[str, ...] = ()
    answer_terms: Tuple[str, ...] = ()
    answer_terms_any: Tuple[str, ...] = ()
    prompt_markers: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SessionScenario:
    id: str
    description: str
    turns: Tuple[SessionTurn, ...]
    tags: Tuple[str, ...] = ()


def _state_doc(goal: str, current: str, next_step: str) -> str:
    return (
        "## Goal\n{}\n\n"
        "## Current State\n{}\n\n"
        "## Next to do if prompted or approved to\n{}\n\n"
        "## User\n"
        "Feeling: Focused.\n"
        "Thinking: Ready to continue."
    ).format(goal, current, next_step)


def _state_answer(prefix: str, document: str) -> str:
    return "{}\n\n<state_edit>\n{}\n</state_edit>".format(prefix, document)


SCENARIOS: Tuple[SessionScenario, ...] = (
    SessionScenario(
        id="sessions/deployment_window",
        description="A fact written to session state must survive into the next session.",
        tags=("state", "continuity"),
        turns=(
            SessionTurn(
                task=(
                    "Track the deployment task and update the session state. "
                    "The deployment window is Friday."
                ),
                final_answer=_state_answer(
                    "I will track the deployment window.",
                    _state_doc(
                        "Track the deployment task.",
                        "Deployment window is Friday. Status: scheduled.",
                        "Confirm the deployment window.",
                    ),
                ),
                state_markers=("Deployment window is Friday",),
                answer_terms=("deployment",),
            ),
            SessionTurn(
                task="When is the deployment window? Answer from the session state.",
                final_answer="The deployment window is Friday.",
                prompt_markers=("Deployment window is Friday",),
                answer_terms=("Friday",),
            ),
        ),
    ),
    SessionScenario(
        id="sessions/task_resume",
        description="A paused task must resume from the persisted next step.",
        tags=("state", "resume"),
        turns=(
            SessionTurn(
                task=(
                    "Track the migration task and update the session state. "
                    "Step 1 is complete; the next step is to run the integration tests."
                ),
                final_answer=_state_answer(
                    "I will track the migration progress.",
                    _state_doc(
                        "Complete the migration.",
                        "Step 1 is complete. The next step is to run the integration tests.",
                        "Run the integration tests.",
                    ),
                ),
                state_markers=("run the integration tests",),
                answer_terms_any=("migration", "state", "updated", "step"),
            ),
            SessionTurn(
                task="What is the next step? Answer from the session state.",
                final_answer="The next step is to run the integration tests.",
                prompt_markers=("run the integration tests",),
                answer_terms=("integration tests",),
            ),
        ),
    ),
    SessionScenario(
        id="sessions/preference_identity",
        description="A user preference must persist in identity and reach the next session.",
        tags=("identity", "preference"),
        turns=(
            SessionTurn(
                task="Remember that my preferred seat is the window seat.",
                final_answer="Noted.\n\n<user_edit>\n- Seat: window\n</user_edit>",
                identity_markers=("Seat: window",),
                answer_terms_any=("noted", "record", "prefer", "got it", "remember"),
            ),
            SessionTurn(
                task="Which seat do I prefer? Answer from my saved identity.",
                final_answer="You prefer the window seat.",
                prompt_markers=("Seat: window",),
                answer_terms=("window",),
            ),
        ),
    ),
    SessionScenario(
        id="sessions/contradiction_update",
        description="A later session must replace a stale state fact, not keep both.",
        tags=("state", "contradiction"),
        turns=(
            SessionTurn(
                task="Update the session state: the release status is blocked.",
                final_answer=_state_answer(
                    "I will record the release status.",
                    _state_doc(
                        "Ship the release.",
                        "Release status is blocked.",
                        "Resolve the blocker.",
                    ),
                ),
                state_markers=("Release status is blocked",),
                answer_terms=("record",),
            ),
            SessionTurn(
                task=(
                    "The release is no longer blocked; it is approved. "
                    "Update the session state."
                ),
                final_answer=_state_answer(
                    "I will update the release status.",
                    _state_doc(
                        "Ship the release.",
                        "Release status is approved.",
                        "Ship the release.",
                    ),
                ),
                prompt_markers=("Release status is blocked",),
                state_markers=("Release status is approved",),
                state_absent=(
                    "Release status is blocked",
                    "Release status: blocked",
                ),
                answer_terms_any=("update", "updating", "updated", "approved", "release"),
            ),
        ),
    ),
)


class _CapturingProvider:
    """Record the exact messages (including state/identity) sent per provider call."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: List[List[Message]] = []

    def complete_turn(self, messages: List[Message], tools: List[Any]) -> ModelTurn:
        self.calls.append(list(messages))
        return provider_turn(self.inner, messages, tools)

    def complete(self, messages: List[Message], tools: List[Any]) -> str:
        self.calls.append(list(messages))
        return provider_turn(self.inner, messages, tools).text


def run(harness: BenchmarkHarness) -> SuiteResult:
    started = time.perf_counter()
    result = SuiteResult(name="sessions")
    turn_rows: List[Dict[str, Any]] = []
    passed_turns = 0
    total_turns = 0
    state_checks: List[float] = []
    prompt_checks: List[float] = []
    answer_checks: List[float] = []
    identity_checks: List[float] = []
    total_tokens = 0
    for scenario in SCENARIOS:
        for run_index in range(harness.config.runs):
            record, diagnostics = _run_scenario(harness, scenario, run_index)
            result.runs.append(record)
            turn_rows.extend(diagnostics["turns"])
            total_turns += len(diagnostics["turns"])
            passed_turns += sum(1 for turn in diagnostics["turns"] if turn["passed"])
            state_checks.extend(diagnostics["state_checks"])
            prompt_checks.extend(diagnostics["prompt_checks"])
            answer_checks.extend(diagnostics["answer_checks"])
            identity_checks.extend(diagnostics["identity_checks"])
            total_tokens += record.total_tokens
    if not result.runs:
        result.error = "no session runs"
        return result

    turn_success = safe_div(passed_turns, total_turns, default=0.0)
    state_rate = mean(state_checks) if state_checks else 1.0
    prompt_rate = mean(prompt_checks) if prompt_checks else 1.0
    answer_rate = mean(answer_checks) if answer_checks else 1.0
    identity_rate = mean(identity_checks) if identity_checks else 1.0
    tokens_per_success = safe_div(total_tokens, max(1, passed_turns), default=0.0)
    score = weighted_score(
        [
            (turn_success * 100.0, 0.55),
            (state_rate * 100.0, 0.15),
            (prompt_rate * 100.0, 0.10),
            (answer_rate * 100.0, 0.10),
            (identity_rate * 100.0, 0.05),
            (score_lower_is_better(tokens_per_success, 4000.0), 0.05),
        ]
    )
    result.score = score
    result.metrics = [
        metric(
            "session_turn_success",
            "Turn checks passed",
            turn_success,
            unit="ratio",
            score=score_higher_is_better(turn_success, 1.0),
            n=total_turns,
        ),
        metric(
            "session_state_continuity",
            "State persisted across turns",
            state_rate,
            unit="ratio",
            score=state_rate * 100.0,
            n=len(state_checks),
        ),
        metric(
            "session_prompt_continuity",
            "Prior state/identity reached the next turn",
            prompt_rate,
            unit="ratio",
            score=prompt_rate * 100.0,
            n=len(prompt_checks),
        ),
        metric(
            "session_answer_accuracy",
            "Answer used the persisted context",
            answer_rate,
            unit="ratio",
            score=answer_rate * 100.0,
            n=len(answer_checks),
        ),
        metric(
            "session_identity_persistence",
            "Identity persisted across turns",
            identity_rate,
            unit="ratio",
            score=identity_rate * 100.0,
            n=len(identity_checks),
        ),
        metric(
            "session_tokens_per_success",
            "Tokens per successful turn",
            tokens_per_success,
            unit="tokens",
            higher_is_better=False,
            score=score_lower_is_better(tokens_per_success, 4000.0),
            n=passed_turns,
        ),
    ]
    result.diagnostics = {
        "scenarios": len(SCENARIOS),
        "turns": turn_rows,
        "requires": ["state", "identity", "multi_session"],
    }
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result


def _run_scenario(
    harness: BenchmarkHarness, scenario: SessionScenario, run_index: int
) -> Tuple[RunRecord, Dict[str, Any]]:
    config = harness.config
    tempdir = tempfile.TemporaryDirectory(prefix="sora-bench-session-")
    root = Path(tempdir.name)
    state = StateManager(
        state_session_id("{}:{}".format(scenario.id, run_index)),
        StateConfig(root=root / "state"),
    )
    identity = IdentityStore(IdentityConfig(root=root / "identity"))
    live = (
        None
        if config.simulated
        else build_live_provider(
            config.provider_kind,
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            temperature=config.temperature,
        )
    )
    turn_rows: List[Dict[str, Any]] = []
    state_checks: List[float] = []
    prompt_checks: List[float] = []
    answer_checks: List[float] = []
    identity_checks: List[float] = []
    total_prompt = 0
    total_completion = 0
    total_requests = 0
    provider_ms = 0.0
    started = time.perf_counter()
    error = ""
    final_answer = ""
    try:
        for turn_index, turn in enumerate(scenario.turns):
            inner = (
                ScriptedProvider([], turn.final_answer)
                if config.simulated
                else live
            )
            capture = _CapturingProvider(inner)
            stateful = StatefulProvider(capture, state)
            recording = RecordingProvider(
                stateful,
                model=config.model or ("simulated" if config.simulated else "live"),
                min_cache_block=config.min_cache_block,
                tokenizer=build_counter(config.tokenizer, config.model),
            )
            agent = Agent(
                provider=recording,
                registry=ToolRegistry(),
                approval=auto_approval(),
                memory=False,
                identity=identity,
                clock=FixedClock(fixed_clock()),
                calendar=False,
                max_steps=4,
                provider_retries=0,
                delegate=False,
            )
            try:
                run_result = agent.run(turn.task)
            except Exception as exc:  # noqa: BLE001 - keep the scenario inspectable
                error = "turn {}: {}: {}".format(
                    turn_index, type(exc).__name__, exc
                )
                turn_rows.append(
                    {
                        "scenario_id": scenario.id,
                        "turn": turn_index,
                        "task": turn.task,
                        "passed": False,
                        "error": error,
                        "checks": {},
                        "answer": "",
                    }
                )
                break
            final_answer = run_result.final_answer or run_result.proposal
            loaded = state.load()
            state_text = loaded.content or ""
            identity_text = identity.load("user").content or ""
            prompt_text = "\n".join(
                message.content for call in capture.calls for message in call
            )
            checks = {
                "answer": _answer_ok(turn, final_answer),
                "state_markers": _semantic_present(
                    turn.state_markers, _state_fact_text(state_text)
                ),
                "state_absent": _all_absent_fold(turn.state_absent, state_text),
                "identity_markers": _semantic_present(
                    turn.identity_markers, identity_text
                ),
                "prompt_markers": _semantic_present(
                    turn.prompt_markers, prompt_text
                ),
                "state_valid": bool(state_text)
                and (loaded.validation is None or loaded.validation.ok),
            }
            if turn.answer_terms:
                answer_checks.append(1.0 if checks["answer"] else 0.0)
            if turn.state_markers or turn.state_absent:
                state_checks.append(
                    1.0
                    if checks["state_markers"] and checks["state_absent"]
                    else 0.0
                )
            if turn.prompt_markers:
                prompt_checks.append(1.0 if checks["prompt_markers"] else 0.0)
            if turn.identity_markers:
                identity_checks.append(
                    1.0 if checks["identity_markers"] else 0.0
                )
            request_tokens = sum(
                request.prompt_tokens + request.completion_tokens
                for request in recording.requests
            )
            total_prompt += sum(request.prompt_tokens for request in recording.requests)
            total_completion += sum(
                request.completion_tokens for request in recording.requests
            )
            total_requests += len(recording.requests)
            provider_ms += sum(request.latency_ms for request in recording.requests)
            turn_rows.append(
                {
                    "scenario_id": scenario.id,
                    "turn": turn_index,
                    "task": turn.task,
                    "passed": all(checks.values()),
                    "checks": checks,
                    "answer": final_answer,
                    "state_text": state_text[:1000],
                    "identity_text": identity_text[:1000],
                    "tokens": request_tokens,
                    "requests": len(recording.requests),
                    "error": "",
                }
            )
    finally:
        close = getattr(live, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - best effort
                pass
        tempdir.cleanup()

    wall_ms = (time.perf_counter() - started) * 1000.0
    passed_turns = sum(1 for row in turn_rows if row["passed"])
    record = RunRecord(
        scenario_id=scenario.id,
        suite="sessions",
        run_index=run_index,
        mode=config.mode,
        task=" | ".join(turn.task for turn in scenario.turns),
        final_answer=final_answer,
        passed=bool(turn_rows) and passed_turns == len(turn_rows) and not error,
        eval_score=safe_div(passed_turns, len(turn_rows), default=0.0),
        eval_checks=["session_turn"] * passed_turns,
        error=error,
        wall_ms=wall_ms,
        provider_ms=provider_ms,
        overhead_ms=max(0.0, wall_ms - provider_ms),
        steps=total_requests,
        provider_calls=total_requests,
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        evaluation={"turns": turn_rows},
        labels={"description": scenario.description},
        tags=list(scenario.tags),
        metadata={
            "turns": len(scenario.turns),
            "state_text": turn_rows[-1].get("state_text", "") if turn_rows else "",
            "identity_text": turn_rows[-1].get("identity_text", "")
            if turn_rows
            else "",
        },
    )
    return record, {
        "turns": turn_rows,
        "state_checks": state_checks,
        "prompt_checks": prompt_checks,
        "answer_checks": answer_checks,
        "identity_checks": identity_checks,
    }


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def _all_present_fold(markers: Tuple[str, ...], text: str) -> bool:
    folded = text.casefold()
    return all(marker.casefold() in folded for marker in markers)


def _all_absent_fold(markers: Tuple[str, ...], text: str) -> bool:
    folded = text.casefold()
    return all(marker.casefold() not in folded for marker in markers)


def _answer_ok(turn: SessionTurn, answer: str) -> bool:
    if not _all_present_fold(turn.answer_terms, answer):
        return False
    if not turn.answer_terms_any:
        return True
    folded = answer.casefold()
    return any(term.casefold() in folded for term in turn.answer_terms_any)


def _semantic_present(markers: Tuple[str, ...], text: str) -> bool:
    """Match markers by their meaningful words, not exact LLM phrasing."""
    folded = text.casefold()
    for marker in markers:
        tokens = [
            token
            for token in re.findall(r"[a-z0-9]+", marker.casefold())
            if token not in _STOPWORDS
        ]
        if tokens and not all(token in folded for token in tokens):
            return False
    return True


def _state_fact_text(state_text: str) -> str:
    """Return the mutable state sections, excluding the echoed Goal text."""
    parts: List[str] = []
    for block in re.split(r"(?m)^##\s+", state_text):
        if not block.strip():
            continue
        title, _, body = block.partition("\n")
        key = title.strip().casefold()
        if key.startswith("current state") or key.startswith("next to do"):
            parts.append(body.strip())
    return "\n".join(parts)
