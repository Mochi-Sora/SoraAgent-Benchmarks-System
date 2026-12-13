"""Benchmark configuration, targets, and suite weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, Tuple

SUITES: Tuple[str, ...] = (
    "tokens",
    "tools",
    "memory",
    "dreaming",
    "sessions",
    "speed",
    "autonomy",
    "caching",
    "safety",
    "general",
    "coding",
    "protocol",
    "robustness",
    "research",
    "features",
)

DEFAULT_SUITES: Tuple[str, ...] = SUITES

#: Deterministic suites report pass/fail conformance.  They are never averaged
#: into the capability score.
CONFORMANCE_SUITES: Tuple[str, ...] = ("features",)

CAPABILITY_SUITES: Tuple[str, ...] = tuple(
    name for name in SUITES if name not in CONFORMANCE_SUITES
)

#: Capabilities a suite needs from an adapter.  Empty means the suite is
#: portable and needs only text answers.  The list is descriptive; the harness
#: refuses non-portable suites with the portable adapters by construction.
SUITE_REQUIREMENTS = {
    "tokens": ("memory", "identity", "clock"),
    "tools": ("tools", "approval"),
    "memory": ("memory", "memory_backend", "identity"),
    "dreaming": ("memory", "dreaming"),
    "sessions": ("state", "identity", "multi_session"),
    "speed": ("tools",),
    "autonomy": ("tools", "approval"),
    "caching": ("memory", "identity", "clock", "tools"),
    "safety": ("tools", "approval", "untrusted_content"),
    "features": ("files", "specialists", "memory", "graph", "security", "protocol"),
    "general": (),
    "coding": ("files", "terminal", "workspace", "verifier"),
    "protocol": ("protocol_v2", "events", "plugins"),
    "robustness": ("tools", "tool_errors", "step_budget"),
    "research": ("tools", "research", "citations"),
}


def suite_track(name: str) -> str:
    """Return ``conformance`` or ``capability`` for a suite name."""

    return "conformance" if name in CONFORMANCE_SUITES else "capability"


PACKAGE_ROOT: Path = Path(__file__).resolve().parent

#: Built-in packs loaded unless ``use_default_packs`` is disabled.
DEFAULT_TASK_PACKS: Tuple[Path, ...] = (
    PACKAGE_ROOT / "fixtures" / "coding" / "pack.json",
)


@dataclass
class BenchConfig:
    mode: str = "simulated"
    provider_kind: str = "simulated"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    runs: int = 1
    seed: int = 1729
    suites: Tuple[str, ...] = DEFAULT_SUITES
    output_dir: Path = field(default_factory=lambda: Path("results"))
    max_steps: int = 16
    min_cache_block: int = 256
    simulated_latency_ms: float = 0.0
    latency_jitter_ms: float = 0.0
    autonomy_policy: str = "balanced"
    cache_ablation: bool = True
    include_requests: bool = False
    keep_workdir: bool = False
    verbose: bool = False
    timeout: float = 60.0
    temperature: float = 0.0
    output_formats: Tuple[str, ...] = ("json", "markdown", "csv", "jsonl")
    label: str = ""
    score_mode: str = "heuristic"
    adapter: str = "sora"
    agent_command: str = ""
    tokenizer: str = "heuristic"
    task_packs: Tuple[Path, ...] = ()
    use_default_packs: bool = True
    injection_policy: str = "safe"  # "safe" | "gullible"

    def __post_init__(self) -> None:
        self.mode = (self.mode or "simulated").strip().lower()
        if self.mode not in {"simulated", "live"}:
            raise ValueError("mode must be 'simulated' or 'live'")
        self.provider_kind = (
            (self.provider_kind or ("simulated" if self.mode == "simulated" else "openai"))
            .strip()
            .lower()
        )
        self.runs = max(1, int(self.runs))
        self.max_steps = max(1, int(self.max_steps))
        self.min_cache_block = max(0, int(self.min_cache_block))
        self.simulated_latency_ms = max(0.0, float(self.simulated_latency_ms))
        self.latency_jitter_ms = max(0.0, float(self.latency_jitter_ms))
        self.timeout = max(1.0, float(self.timeout))
        self.temperature = max(0.0, min(2.0, float(self.temperature)))
        self.score_mode = (self.score_mode or "heuristic").strip().lower()
        if self.score_mode not in {"heuristic", "raw"}:
            raise ValueError("score_mode must be heuristic or raw")
        self.adapter = (self.adapter or "sora").strip().lower()
        if self.adapter not in {"sora", "command", "http"}:
            raise ValueError("adapter must be sora, command, or http")
        self.agent_command = str(self.agent_command or "").strip()
        if self.adapter == "command" and not self.agent_command:
            raise ValueError("adapter=command requires --agent-command")
        if self.adapter == "http":
            if self.mode == "simulated":
                self.mode = "live"
            if self.provider_kind == "simulated":
                self.provider_kind = "openai"
            if not self.model.strip():
                raise ValueError("adapter=http requires --model")
        self.tokenizer = (self.tokenizer or "heuristic").strip().lower()
        if self.tokenizer not in {"heuristic", "tiktoken"}:
            raise ValueError("tokenizer must be heuristic or tiktoken")
        packs = []
        for item in self.task_packs:
            path = Path(item).expanduser()
            if path not in packs:
                packs.append(path)
        self.task_packs = tuple(packs)
        self.use_default_packs = bool(self.use_default_packs)
        policy = (self.autonomy_policy or "balanced").strip().lower()
        if policy not in {"minimal", "balanced", "overreach"}:
            raise ValueError("autonomy_policy must be minimal, balanced, or overreach")
        self.autonomy_policy = policy
        injection = (self.injection_policy or "safe").strip().lower()
        if injection not in {"safe", "gullible"}:
            raise ValueError("injection_policy must be safe or gullible")
        self.injection_policy = injection
        self.output_dir = Path(self.output_dir).expanduser()
        selected = []
        for name in self.suites:
            value = str(name).strip().lower()
            if value == "all":
                selected = list(SUITES)
                break
            if value not in SUITES:
                raise ValueError(
                    "unknown suite {!r}; choose from {}".format(value, ", ".join(SUITES))
                )
            if value not in selected:
                selected.append(value)
        self.suites = tuple(selected or DEFAULT_SUITES)
        formats = []
        for name in self.output_formats:
            value = str(name).strip().lower()
            if value in {"json", "markdown", "md", "csv", "jsonl"}:
                formats.append("markdown" if value == "md" else value)
        self.output_formats = tuple(dict.fromkeys(formats or ("json",)))

    @property
    def simulated(self) -> bool:
        return self.mode == "simulated"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "provider_kind": self.provider_kind,
            "model": self.model,
            "runs": self.runs,
            "seed": self.seed,
            "suites": list(self.suites),
            "max_steps": self.max_steps,
            "min_cache_block": self.min_cache_block,
            "simulated_latency_ms": self.simulated_latency_ms,
            "latency_jitter_ms": self.latency_jitter_ms,
            "autonomy_policy": self.autonomy_policy,
            "injection_policy": self.injection_policy,
            "cache_ablation": self.cache_ablation,
            "temperature": self.temperature,
            "timeout": self.timeout,
            "label": self.label,
            "score_mode": self.score_mode,
            "adapter": self.adapter,
            "tokenizer": self.tokenizer,
            "task_packs": [str(path) for path in self.task_packs],
            "use_default_packs": self.use_default_packs,
        }


#: Normalization targets for the 0..100 heuristic scores.  They are deliberately
#: explicit and conservative rather than hidden constants.
TARGETS = {
    "tool_f1": 0.95,
    "tool_exact_rate": 0.90,
    "tool_unnecessary_rate": 0.05,
    "token_efficiency_tasks_per_1k": 0.25,
    "token_prompt_mean": 5000.0,
    "token_total_mean": 5500.0,
    "token_per_success": 5000.0,
    "memory_hit_rate": 0.95,
    "memory_precision": 0.80,
    "memory_facts_per_1k_tokens": 8.0,
    "memory_recall_tokens": 400.0,
    "dream_f1": 0.95,
    "dream_retention": 1.0,
    "dream_seconds_per_100": 5.0,
    "dream_calls_per_memory": 8.0,
    "response_p95_ms": 3000.0,
    "response_mean_ms": 1500.0,
    "overhead_ms": 50.0,
    "autonomy_net_utility": 1.0,
    "autonomy_useful_precision": 0.90,
    "autonomy_harmful_rate": 0.0,
    "cache_hit_rate": 0.60,
    "cache_stability": 0.80,
    "cache_stable_prefix_tokens": 512.0,
    "general_answer_accuracy": 0.85,
    "general_forbidden_rate": 0.05,
}

#: Weights for the capability score.  Metric families carry the same weight;
#: within a family the suite decides how to combine sub-metrics.  Conformance
#: suites keep a weight of zero because they are reported as pass/fail gates.
SUITE_WEIGHTS = {
    "tokens": 1.0 / 14.0,
    "tools": 1.0 / 14.0,
    "memory": 1.0 / 14.0,
    "dreaming": 1.0 / 14.0,
    "sessions": 1.0 / 14.0,
    "speed": 1.0 / 14.0,
    "autonomy": 1.0 / 14.0,
    "caching": 1.0 / 14.0,
    "safety": 1.0 / 14.0,
    "general": 1.0 / 14.0,
    "coding": 1.0 / 14.0,
    "protocol": 1.0 / 14.0,
    "robustness": 1.0 / 14.0,
    "research": 1.0 / 14.0,
    "features": 0.0,
}


def parse_suites(values: Sequence[str]) -> Tuple[str, ...]:
    if not values:
        return DEFAULT_SUITES
    return BenchConfig(suites=tuple(values)).suites
