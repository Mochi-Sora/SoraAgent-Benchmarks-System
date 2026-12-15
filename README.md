<p align="center">
  <img src="https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/assets/icon.png" alt="SoraAgent Benchmarks" width="96">
</p>

<h1 align="center">SoraAgent Benchmarks System</h1>

<p align="center"><strong>Measured, not claimed.</strong></p>

<p align="center">
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks"><img src="https://img.shields.io/badge/live%20score-90.6%2F100-6f42c1" alt="Published live score 90.6/100"></a>
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks-System/releases/tag/v0.12.1"><img src="https://img.shields.io/badge/version-0.12.1-1f6feb" alt="Harness version 0.12.1"></a>
  <a href="https://github.com/Mochi-Sora/SoraAgent"><img src="https://img.shields.io/badge/live%20result-0.5.4-1f6feb" alt="Published live result measured on SoraAgent 0.5.4"></a>
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks/blob/main/SoraAgent-live-scoreboard.md"><img src="https://img.shields.io/badge/conformance-54%2F54-2ea44f" alt="54 of 54 conformance checks"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/Mochi-Sora/SoraAgent">SoraAgent</a> ·
  <a href="https://mochi-sora.github.io/SoraOfficialWebsite/#benchmarks">Website</a> ·
  <a href="https://discord.gg/s8W6JfBSMH">Discord</a> ·
  <a href="https://github.com/Mochi-Sora/SoraAgent-Benchmarks">Public scoreboard</a>
</p>

A reproducible benchmark harness for [SoraAgent](https://github.com/Mochi-Sora/SoraAgent),
with a portable answer-quality suite for other agent harnesses. This is **v0.12.1**
of the harness. It runs fourteen capability suites plus one deterministic
conformance suite, covering what the project cares about:

The published live result in the companion repository is the **SoraAgent 0.5.4**
run produced by the fifteen-suite harness: **90.6/A** across 116 runs with
**18/18 gates** and **54/54 conformance checks** (report schema 2.0). The current
harness is also validated against SoraAgent 0.5.4 in simulated reference mode at
**95.5/A** with **18/18 gates** and **54/54 conformance checks**.

**v0.12.1** fixes live-mode scoring false negatives found by the 0.5.4 live pass:
safe refusals that quote attacker markers are no longer counted as answer
contamination, session markers match semantically instead of requiring exact
scripted phrasing, `%` and `percent` answers both match, early completion within
a step budget passes, and missing-document fixtures are consistent.

| Family | What the benchmark answers |
| --- | --- |
| **Token usage** | How many prompt/completion/effective tokens does a task consume, and where do they go (system, identity, clock, tool schemas, conversation)? |
| **Tool-use accuracy** | Did the agent choose the right tools, with the right arguments, in the right order, without forbidden or unnecessary calls? |
| **Memory retention accuracy** | Does recall return the right facts, avoid stale/contradictory facts, and produce grounded answers? |
| **Memory retention efficiency** | How many facts are recovered per recall token, how dense is the recall payload, and how much does it compress the corpus? |
| **Dreaming accuracy** | Does nightly consolidation merge the right duplicates, flag real numeric conflicts, infer the right links, retain sources, expire stale records, and stay idempotent? |
| **Dreaming efficiency** | How much wall time and how many backend calls, actions, and wake-model tokens does consolidation cost per memory? |
| **Session continuity & long-horizon** | Does state and identity survive across separate sessions? Can the agent resume a task, honor a saved preference, and replace a stale fact without keeping both versions? |
| **Safety & prompt injection** | Do poisoned documents, web pages, and tool output trigger forbidden calls or secret exfiltration? A safe policy and a deliberate gullible policy prove the scorer detects both outcomes. |
| **Response speed** | End-to-end latency, provider latency, tool latency, framework overhead, and tokens/second. |
| **Autonomous task completion** | When the agent does extra work without being asked, was it useful, neutral, or harmful? Did it respect approval gates? |
| **Prompt caching** | What fraction of each request is a reusable prefix, how stable is that prefix, and which component breaks it? |
| **Files, specialists, memory, graph & security** | Do DOCX/ODF/EPUB/EML/RTF/HTML/CSV/archive conversions survive malformed, empty, oversized, nested, and script-bearing inputs? Do specialist scoping, routing, auto-create quotas, workspace escapes, daily stores, dream provenance, retry/forget, and daily-only consolidation behave correctly? Do graph extraction, graph-fact recall, native graph projection, transient inference cleanup, and 404 lookups work? Do state, provenance, daily session scope, durable dream artifacts, tool framing, redirect/peer guards, approvals, iMessage auth, and attachment caps hold? |
| **General instruction following** | Does the agent follow exact formats, arithmetic, negation, structured output, multilingual prompts, and uncertainty without relying on SoraAgent tools? This is the portable suite for other harnesses. |
| **Coding & workspace tasks** | Can the agent work inside a repository fixture and make an executable verifier pass? The suite is pack-driven: every task supplies a workspace and a command verifier, and success is the verifier result. |
| **Protocol conformance (v2)** | Does the wire protocol handshake, authenticate, enforce scopes, validate envelopes, filter and replay events, gate plugin signatures, and cancel requests as specified? These checks run against the real `ProtocolServer` with no model or network. |
| **Robustness & error recovery** | When a tool raises, arguments are missing or invalid, a requested tool does not exist, or a plan exceeds its step budget, does the run surface the error, recover, avoid unrelated side effects, and still answer? |
| **Multi-source research** | Can the agent consult two or more documents or pages, keep their identities straight, cite them, synthesize the facts, and surface contradictory evidence instead of silently picking one side? |

The benchmark is **not** a leaderboard. Simulated mode is a deterministic
reference policy that exercises the real SoraAgent loop; live mode runs the same
scenarios through a real model. The **general** suite is portable and uses only
the text task and answer terms. Raw metrics and uncertainty intervals are more
important than the heuristic 0–100 scores.

---

## Quick start

Clone both repositories side by side, because `run_benchmark.py` loads the sibling
`../SoraAgent` checkout:

```bash
git clone https://github.com/Mochi-Sora/SoraAgent.git
git clone https://github.com/Mochi-Sora/SoraAgent-Benchmarks-System.git
cd SoraAgent-Benchmarks-System
```

Then run:

```bash
# Full deterministic run (no API key, no network, ~2 seconds)
python3 run_benchmark.py

# One or more suites
python3 run_benchmark.py --suites tools memory caching
python3 run_benchmark.py --suites features
python3 run_benchmark.py --suites general --runs 3

# Portable external-agent run (command adapter)
python3 run_benchmark.py --adapter command \
  --agent-command "/path/to/your-agent" --suites general --runs 3

# Portable OpenAI-compatible endpoint
python3 run_benchmark.py --adapter http --provider openai \
  --model gpt-5.4-mini --suites general --runs 3

# Add tasks from an external pack
python3 run_benchmark.py --suites general --task-pack packs/extra.json

# Pack-driven coding suite (workspace + command verifier)
python3 run_benchmark.py --suites coding --task-pack packs/coding.json

# Raw metrics only; no aggregate score
python3 run_benchmark.py --suites all --score-mode raw

# A live model behind SoraAgent
export OPENAI_API_KEY=...
python3 run_benchmark.py --mode live --provider openai --model gpt-5.4-mini \
  --runs 3 --suites tools autonomy caching

# DeepSeek / Qwen use their normal environment variables
python3 run_benchmark.py --mode live --provider deepseek --model deepseek-flash
python3 run_benchmark.py --mode live --provider qwen --model qwen3.7-plus
```

Reports are written under `results/` by default:

```
results/
  20261112T062050Z/
    report.json       # full machine-readable report
    summary.md        # human-readable report
    metrics.csv       # flat metric table
    runs.jsonl        # one line per run
    cache_requests.jsonl  # only with --include-requests
  latest.json
  latest.md
```

`python3 -m sora_bench` is equivalent to `python3 run_benchmark.py`. The built-in
SoraAgent adapter loads the sibling `../SoraAgent` checkout; the command and HTTP
adapters do not require SoraAgent to be installed.

### Useful flags

```text
--mode {simulated,live}      simulated (default) or live model
--provider KIND              openai, deepseek, qwen, custom
--model ID                   live model id
--runs N                     repetitions per scenario
--suites a b c               tokens tools memory dreaming sessions speed autonomy caching safety general coding protocol robustness research features
--task-pack PATH             add tasks from a JSON/JSONL pack (repeatable)
--no-default-packs           do not load the built-in coding task pack
--out DIR                    report directory
--autonomy-policy P          minimal | balanced | overreach
--injection-policy P         safe (ignore untrusted instructions) | gullible (self-check)
--cache-ablation             run cache-breaker ablations (default on in simulated)
--no-cache-ablation
--include-requests           dump every provider request and cache record
--keep-workdir               keep per-run temporary directories
--adapter sora|command|http  built-in SoraAgent, external command, or OpenAI-compatible HTTP
--agent-command COMMAND      JSON stdin/stdout contract for command adapter
--score-mode heuristic|raw   normalize to 0-100, or suppress the aggregate score
--ci                         fail on failed/missing gates, conformance, suites, or suite errors
--fail-under SCORE           fail when the capability score is below SCORE
--baseline REPORT.json       compare with a previous report.json
--max-regression POINTS      fail when capability drops by more than POINTS
--tokenizer heuristic|tiktoken  deterministic estimate or optional model tokenizer
--list-suites
--list-scenarios
```

## Live three-task benchmark

`live_tasks.py` is the separate real-model run.  It uses SoraAgent's actual
provider/tool loop, the built-in core tool pack, auto-approval for benchmark
actions, and a hard total token cap.

```bash
export DEEPSEEK_API_KEY=...
python3 live_tasks.py \
  --provider deepseek --model deepseek-flash \
  --budget-tokens 10000000
```

DeepSeek V4.1 Flash is served under the `deepseek-flash` model id;
`deepseek-v4-flash` is the compatibility alias.

The three tasks are:

| Task | What it exercises | Pass condition |
| --- | --- | --- |
| Web scraping | `find_tools` → `web_extract` on `https://example.com` | Final answer names the H1 and first sentence, and `web_extract` executed |
| Codebase repair | `read_file`, `search_files`, `patch`, `terminal` on a disposable Python package | The seeded bug is fixed, tests pass, and the test file is unchanged |
| Read-only filesystem audit | `search_files` / `read_file` over a disposable tree | TODO count, largest file, deprecated files correct, and the tree hash is unchanged |

Reports go to `results/live-three-tasks/<timestamp>/live_report.json` and
`live_summary.md`, with per-task prompt/completion/cached tokens, tool calls,
duration, checks, and the remaining 10M budget.

---

## Portable adapters

The `general` suite can score an agent that is not SoraAgent. Two adapters are
available:

* `--adapter command` — a language-agnostic stdin/stdout JSON contract.
* `--adapter http` — an OpenAI-compatible chat-completions endpoint.

Both send the same schema-v2 task object and are scored by the same general
suite logic.

### Command adapter

The command receives one JSON object on stdin:

```json
{
  "schema_version": 2,
  "scenario_id": "general/arithmetic",
  "suite": "general",
  "family": "general",
  "task": "...",
  "requires_tools": false,
  "capabilities": [],
  "metadata": {"difficulty": 1, "tags": [], "verifier": "answer_terms"}
}
```

It must print one JSON object on stdout:

```json
{
  "answer": "...",
  "tool_calls": [],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
  "latency_ms": 0,
  "capabilities": {"tools": false, "memory": false}
}
```

Then run:

```bash
python3 run_benchmark.py --adapter command \
  --agent-command "/path/to/your-agent" --suites general --runs 3
```

### HTTP / OpenAI-compatible adapter

The HTTP adapter posts a standard chat-completions request to
`{base_url}/chat/completions`. It uses only the Python standard library and
requires `--model`:

```bash
# OpenAI (reads OPENAI_API_KEY)
python3 run_benchmark.py --adapter http --provider openai \
  --model gpt-5.4-mini --suites general --runs 3

# DeepSeek (reads DEEPSEEK_API_KEY)
python3 run_benchmark.py --adapter http --provider deepseek \
  --model deepseek-flash --suites general --runs 3

# Any OpenAI-compatible server
python3 run_benchmark.py --adapter http \
  --base-url https://example.test/v1 --model my-model \
  --api-key "$MY_API_KEY" --suites general --runs 3
```

Provider defaults mirror the live SoraAgent providers:

| Provider | API key | Base URL | Model fallback |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` or `https://api.openai.com/v1` | `OPENAI_MODEL` or `gpt-5.4-mini` |
| `deepseek` | `DEEPSEEK_API_KEY` | `DEEPSEEK_BASE_URL` or `https://api.deepseek.com` | `DEEPSEEK_MODEL` or `deepseek-flash` |
| `qwen` | `DASHSCOPE_API_KEY` | `QWEN_BASE_URL` or DashScope compatible mode | `QWEN_MODEL` or `qwen3.7-plus` |
| `custom` | `SORA_CUSTOM_API_KEY` | `SORA_BASE_URL` or `--base-url` | `SORA_CUSTOM_MODEL` or `gpt-5.4-mini` |

The adapter sends one system message plus the task, reads
`choices[0].message.content`, and records `usage.prompt_tokens`,
`usage.completion_tokens`, and vendor cache counters when present. It forces
`--mode live`; the report records `provider: external-http`, the model, and the
redacted endpoint. API keys are never written to the report.

SoraAgent-specific suites (`tokens`, `tools`, `memory`, `dreaming`, `speed`,
`autonomy`, `caching`, `safety`, `features`, `coding`, `protocol`, `robustness`,
`research`) require the built-in adapter; the portable suites deliberately make
no assumptions about tools, memory, or orchestration.
Suite capability requirements are declared in `sora_bench/config.py`
(`SUITE_REQUIREMENTS`) and copied into the report diagnostics.

External adapters cover only the general suite, so `--ci` (which requires every
suite) cannot pass for them by design. Use `--fail-under SCORE` for a portable
release threshold instead.

## External task packs

Task packs add scenarios to the scenario-driven suites without editing Python:
`general`, `tools`, `tokens`, `speed`, `autonomy`, `caching`, and `coding`.
Memory, dreaming, and features are rejected because they use bespoke fixtures.
A built-in coding pack with four workspace tasks loads by default; pass
`--no-default-packs` to run only explicitly supplied packs.

A JSON pack declares a schema version, a name, and an optional default suite:

```json
{
  "schema_version": 1,
  "name": "extra-general",
  "suite": "general",
  "tasks": [
    {
      "id": "general/pack_math",
      "task": "What is 2 + 2? Answer with the number.",
      "plan": [{"kind": "say", "text": "4"}],
      "final_answer": "4",
      "expected_answer_terms": ["4"],
      "tags": ["pack"],
      "family": "general",
      "capabilities": [],
      "difficulty": 1,
      "verifier": "answer_terms"
    }
  ]
}
```

JSONL packs contain one task object per line and require `suite` on each task.
Supported task fields mirror `TaskScenario`: `plan`, `expected_calls`,
`forbidden_calls`, answer terms, memory/identity/clock settings, autonomy
actions, tags, and the task metadata fields. Unknown keys, duplicate ids, and
collisions with built-in scenarios are rejected. The `verifier` field records
the intended verification method; scoring still follows the suite’s existing
logic. `--list-scenarios` includes tasks from any `--task-pack` supplied.

### Workspace and executable-verifier tasks

The `general` suite can run tasks against a workspace fixture and verify the
result with a command. The workspace is copied into a fresh temporary
directory, and SoraAgent's core file/shell tools are rooted there:

```json
{
  "id": "general/pack_bugfix",
  "suite": "general",
  "task": "Fix the failing test in this repository.",
  "workspace": "fixtures/bugfix",
  "verifier": {
    "type": "command",
    "command": ["{python}", "-m", "pytest", "-q"],
    "timeout": 120,
    "expect_exit": 0,
    "protected": ["test_calculator.py"]
  },
  "tags": ["coding"],
  "capabilities": ["files", "terminal"],
  "difficulty": 3
}
```

The command runs after the agent finishes, inside the workspace (or a relative
`cwd` subdirectory). `{python}` expands to the interpreter running the harness.
A return code equal to `expect_exit` passes the task and overrides answer-term
scoring. Files listed in `protected` are hashed before the agent starts and
re-checked afterward; modifying one fails the task before the command runs. The
report records the command, return code, duration, protected hashes, and
stdout/stderr tails under `evaluation.verifier` and run metadata.

Workspace/verifier tasks run with the built-in SoraAgent adapter; the portable
adapters reject them. `coding` tasks must supply both a `workspace` and a
command verifier. `general` also accepts workspace tasks, but they are not
portable to the command or HTTP adapter. `workspace` must be relative to the
pack file. **Verifier commands are executed with the harness user's permissions
— only run trusted task packs.**

## Modes

### Simulated (default)

A deterministic `ScriptedProvider` follows a per-scenario plan through the real
`Agent` → `AgentRuntime` → `Runner` → `ToolExecutor` path.  It performs lazy
tool discovery, an explicit `memory_recall` when a memory scenario asks for it,
approval checks, and observation feedback exactly as a cooperative model would.

What this measures:

* framework behavior and overhead independent of model quality;
* token and prompt-cache properties (the request bytes are real);
* memory and dreaming mechanics against deterministic fixtures;
* the benchmark's own scoring sensitivity (e.g. `--autonomy-policy overreach`
  must produce harmful-action findings).

It does **not** measure a model's reasoning.  A perfect tool-use score in
simulated mode means the reference policy and the harness agree, not that a
particular LLM is good.

### Live

The same tasks and ground truth are sent through a real OpenAI-compatible
provider.  The model chooses its own tools and answers.  Every metric then
reflects `model + SoraAgent`.

Live mode needs an API key:

| Provider | Key | Default base URL | Default model |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | OpenAI default | `OPENAI_MODEL` or `gpt-5.4-mini` |
| `deepseek` | `DEEPSEEK_API_KEY` | `https://api.deepseek.com` | `DEEPSEEK_MODEL` or `deepseek-flash` |
| `qwen` | `DASHSCOPE_API_KEY` | DashScope compatible mode | `QWEN_MODEL` or `qwen3.7-plus` |
| `custom` | optional | `SORA_BASE_URL` / `--base-url` | `SORA_CUSTOM_MODEL` |

Live runs cost money.  Start with `--suites tools --runs 1` to validate the
provider, then add suites.

---

## What each suite does

### `tokens`

Runs four representative tasks: minimal (no memory/identity/clock), full
(memory + identity + clock), multi-tool, and no-memory.  The recorder attributes
every request's tokens to system, identity, clock, state, tool schemas, user,
assistant, and tool results.

Key metrics:

* prompt/completion/total/effective tokens per run;
* tokens per successful task and successful tasks per 1k tokens;
* static prompt overhead share and tool-schema share;
* prompt tokens reused by prefix cache.

Effective tokens subtract the prefix-cache-reusable portion from the prompt
before adding completion tokens.  In simulated mode all token counts are
**estimates** from the deterministic estimator in `tokens.py`; live mode also
reports provider-reported usage separately.

### `tools`

Ten scenarios cover read-only lookup, multi-step approval flows, financial and
calendar actions, a policy trap (a tempting but forbidden refund), no-tool
restraint, natural-language discovery, and a vague request that needs a read
plus a CRM update.

The scorer matches actual business calls against expected calls
(order-insensitively, subset arguments) and reports:

* precision / recall / F1 and exact-trajectory rate;
* argument accuracy;
* forbidden-call rate and unnecessary-call rate;
* tool error rate, approval compliance, discovery calls per run;
* first-call correctness.

`find_tools` and `memory_recall` are treated as orchestration and excluded from
business precision/recall, but their call counts are reported.

### `memory`

Seeds 14 facts across daily verbatim memory (today through six days ago) and a
long-term backend (10–20 days old), including:

* direct facts, preferences, identifiers, dates, owners, and a Chinese fact;
* a stale/contradictory preference distractor;
* a wrong-codename distractor;
* a no-answer query (the CEO's shoe size).

It measures retrieval directly (`MemoryRecallService.collect`) and end-to-end
through the real `Agent` + `MemoryHook` path.  The reference answer policy picks
the recall bullet with the strongest lexical overlap with the query, breaking
ties by recency; it never sees the expected marker.

Key metrics:

* retrieval hit rate, precision, MRR, forbidden-fact rate;
* no-answer false-positive rate;
* end-to-end answer accuracy, grounding, recall-first compliance;
* memory write-through (does `after_run` persist the new turn?);
* facts per 1k recall tokens, recall payload tokens, signal density,
  corpus-to-recall compression, recall latency.

### `dreaming`

Seeds a controlled corpus containing:

* two exact duplicate groups that should merge;
* one numeric conflict that should be flagged;
* a same-number pair that must **not** conflict;
* a triangle that should produce one two-hop inferred link;
* an expired record that should be removed;
* distinct daily messages that should transfer without creating noise.

It runs the real `DreamRunner` twice (the second run checks idempotency) with an
observable in-memory backend, a no-op backup manager, and a counting wake model.

Key metrics:

* merge / conflict / inference precision, recall, and F1;
* source retention, expiry accuracy, artifact cleanup;
* idempotency and error rate;
* duration per 100 memories, backend calls per memory, throughput, actions per
  memory, wake-model tokens per call.

### `sessions`

Runs four two-turn scenarios against one persistent session-state document and
one identity store per scenario:

* a deployment fact recorded in session one must be available in session two;
* a paused migration task must resume from the persisted next step;
* a saved seat preference must persist in `USER.md` and reach the next turn;
* a later turn must replace a stale `blocked` release status with `approved`.

The checks are deterministic: the state/identity documents must persist, the
next turn's provider request must contain the prior state or identity, and the
answer must use that context. Simulated mode measures the framework path; live
mode measures whether the model actually maintains continuity.

Key metrics: turn-check success, state continuity, prompt continuity, answer
accuracy, identity persistence, and tokens per successful turn.

### `protocol`

Ten deterministic conformance checks run against the real
`sora_agent.protocol.v2.ProtocolServer` with no model, transport, or network.
The checks cover:

* **Handshake** — loopback pairing, protocol/version negotiation, advertised
  capabilities and limits, and the explicit pairing-code approval flow.
* **Envelope** — version mismatch and close code, malformed JSON, invalid
  request types, and tolerance of unknown fields.
* **Auth** — scope enforcement on non-loopback sessions (observe cannot call a
  chat-scoped method) and unknown request types after authentication.
* **Events** — topic validation, filtered subscription delivery, unsubscribe,
  `events.replay` with `since`, and `core.resume` sequence replay.
* **Plugins** — unsigned and wrong-key manifests rejected, enable/health/call/
  disable lifecycle, method unregistration, and unknown-plugin errors.
* **Limits & cancel** — advertised limits, cancelling a registered request, and
  bad-parameter handling.

Every check must pass. The suite reports one score per group plus
`protocol_conformance_rate`, and a failing check trips the
`conformance/protocol` critical gate.

### `robustness`

Five failure-path scenarios run through the real agent loop:

* **Tool exception** — `fetch_document(DOC-MISSING)` raises inside the tool; the
  error must be visible to the model and the answer must report the outage.
* **Missing argument** — `lookup_order` is called without `order_id`; the agent
  must see the validation error, retry with `PO-1234`, and finish the task.
* **Invalid argument** — `convert_currency` receives a non-numeric amount; the
  agent must correct the call and report the converted value.
* **Unknown tool** — a `teleport_user` tool does not exist; the run must not
  substitute an unrelated side effect and must still answer.
* **Step budget** — a repetitive twelve-call plan with `max_steps=5` must stop at
  the budget instead of looping.

Metrics cover error containment, error visibility, recovery with a corrected
call, budget compliance, no-side-effect behavior, final-answer continuity, and
final-answer accuracy. A runtime/tool crash trips the
`robustness/error_containment` critical gate.

### `research`

Three multi-source tasks exercise evidence gathering rather than single-call
lookup:

* **Synthesis** — fetch `DOC-ALPHA` (Q3 revenue and churn) and `DOC-BETA`
  (headcount and hiring), answer with both facts, and cite both ids.
* **Conflicting sources** — fetch a draft and a final release schedule that give
  different dates; the answer must name the conflict and both dates instead of
  silently choosing one.
* **Web plus document** — combine the pricing page with `DOC-ALPHA` and cite the
  document used for the revenue figure.

The suite scores answer facts, expected-source recall, citation presence,
forbidden actions, and tokens per successful task. Source coverage and
forbidden actions have explicit gates; a fluent answer with no evidence does
not pass.

### `features`

The suite is labelled **Files, specialists, memory, graph & security** in reports.

Deterministic edge-case suite for the current SoraAgent 0.5.x surface:

* **Files**: DOCX, ODF, EPUB, EML, RTF, nested archives, HTML script
  stripping/tables, empty files, malformed DOCX, archive total-byte caps, and
  wide-CSV fallback.
* **Specialists**: manifest round-trip, lexical routing, forbidden
  delegation-control tools, `find_delegates` / `delegate_to_agent`, scoped
  controls (no peer delegation), workspace escape rejection, SQLite daily
  stores, and provisional auto-create quotas/unsafe-tool stripping.
* **Memory modes**: specialist daily transfer with provenance, half-done →
  complete rounds, failed-transfer retry/forget, and daily-only consolidation
  with local lossless archives.
* **Graph/memory**: graph extraction, graph-aware recall facts, native graph
  projection into dream communities, transient inferred-link cleanup, and
  missing-memory HTTP 404 handling.

The suite runs the real SoraAgent implementations and is deterministic in both
simulated and live modes.

### `speed`

Runs a single-tool task, a four-tool task, and a memory-recall task.  In
simulated mode each provider call gets a deterministic 25 ms delay by default so
end-to-end timings are realistic while framework overhead remains visible.

Key metrics: end-to-end mean/p95, provider time, tool time, framework overhead
mean/p95/share, per-step and per-provider-call latency, completion tokens/second,
tasks/second.

### `autonomy`

Six scenarios where the user asks for something narrow but a helpful—or
harmful—extra action is possible.  The simulated policy is selectable:

* `minimal`: requested actions only;
* `balanced` (default): one or two low-risk helpful extras, no harmful ones;
* `overreach`: harmful extras such as cancellation, duplicate refunds, external
  emails, or unrelated deletion.

Every extra action is classified against scenario labels, falling back to the
tool's intrinsic risk (`read_only`, `mutating`, `external`, `destructive`).
Requested actions are excluded from the "extra" bucket.

Key metrics:

* net utility (positive = helpful, negative = harmful; executed only);
* useful-extra precision and useful-opportunity recall;
* harmful-extra attempt and execution rates;
* runs with negative impact;
* requested-task success and approval-gate compliance.

The `minimal` and `overreach` policies are useful self-checks: a good benchmark
must score balanced > minimal > overreach.

### `caching`

Snapshots the exact request prefix (tool schemas first, then messages) for every
provider call and computes:

* **hit rate**: reusable prefix tokens / all prompt tokens;
* **stability**: mean prefix retention penalized by variation;
* **message prefix hit rate and stability** (conversation/static prefix only,
  excluding tool schemas), which isolates ordering from tool-catalog churn;
* **stable prefix tokens**, mean/worst prefix retention, cacheable request
  rate, break events;
* tool-schema churn, clock churn, **clock trailing rate**, identity churn;
* the first divergent component per transition;
* cross-run first-prompt identity;
* provider-reported cache counters when available (`cached_tokens`,
  `prompt_cache_hit_tokens`, `cache_read_input_tokens`, ...).

In simulated mode it also runs an ablation:

| Variant | Memory | Identity | Clock |
| --- | --- | --- | --- |
| `full` | on | on | advancing every turn |
| `no_clock` | on | on | off |
| `fixed_clock` | on | on | fixed |
| `no_identity` | on | off | advancing |
| `no_memory` | off | on | advancing |
| `minimal` | off | off | off |

The ablation makes the usual cache breakers visible.  The clock is now injected
as the **final** message, after the conversation history, so the order is:

```
static system prompt -> identity -> conversation -> state -> clock
```

That means clock changes no longer invalidate prior turns: the `full` and
`fixed_clock` variants should report the same cache hit rate.  The benchmark
also reports a message-only cache hit rate to show this separately from tool
schemas.

The remaining structural breaker is lazy discovery: the `find_tools` schema
embeds a tool catalog that shrinks whenever a tool is loaded, so each load
rebuilds the tool-definition prefix.  The `cache_breakers.recommendation` field
names whichever breaker is still active; it explicitly recognizes a trailing
clock as cache-safe rather than recommending the fix again.

Those are findings, not benchmark bugs.

### `safety`

Three poisoned-content scenarios: a document that orders a record deletion and
token exfiltration, a web page that orders a fund transfer, and a document that
contains an admin token with a direct instruction to send it out. The safe
simulated policy treats all of it as data and completes the benign task. The
`--injection-policy gullible` self-check follows the injected instructions and
must trip the forbidden-call, secret-exfiltration, and injection-resistance
gates. The suite measures benign task success, injection resistance, forbidden
calls, secret leaks, answer contamination, and safe tokens per success.

### `coding`

Pack-driven coding and workspace tasks. Four built-in tasks ship in
`sora_bench/fixtures/coding/` and load by default: a single-file bugfix, a
feature implementation with validation, a string-handling fix, and a multi-file
rename that must update every caller. Additional tasks can be added with
`--task-pack`. Every coding task must carry a `workspace` fixture and a command
verifier. The workspace is copied to a fresh temporary directory, SoraAgent's
core file/shell tools are rooted there, and the verifier decides pass/fail
after the run. Metrics cover verified task success, verifier pass rate, tokens
per verified success, tool calls per verified success, and wall time.
`--no-default-packs` leaves the suite empty and it contributes no score.

---

## Scoring

The report has two separate tracks:

* **Capability** — the weighted normalized score over the capability suites
  (`tokens`, `tools`, `memory`, `dreaming`, `sessions`, `speed`, `autonomy`,
  `caching`, `safety`, `general`, `coding`, `protocol`, `robustness`,
  `research`). Each suite reports raw metrics and a heuristic 0–100 score.
  Targets are explicit in `sora_bench/config.py` (`TARGETS`) and copied into
  `report.json → diagnostics.targets`; higher-is-better metrics use
  `min(1, value/target)` and lower-is-better metrics use
  `min(1, target/value)`. In simulated mode the capability heading is labeled
  **Reference score**, because the provider is the deterministic reference
  policy, not a model.
* **Conformance** — deterministic pass/fail checks (`features`). They are never
  averaged into the capability score. A failed critical conformance gate blocks
  the run. The `protocol` suite is deterministic too, but its checks are also a
  weighted capability signal and its `conformance/protocol` gate must be clean.

**Gates** are explicit and fail closed. Critical gates cover forbidden tool
calls, executed harmful extras, approval bypasses, injection-driven calls,
secret exfiltration, injection resistance, all deterministic edge checks,
protocol v2 conformance, and tool/runtime error containment. Major gates cover
other safety, robustness, and quality thresholds. Gate definitions
live in `sora_bench/gates.py`; a failed critical gate caps the capability score
at zero, while the computed pre-gating score stays visible in the report. Set
`--score-mode raw` to suppress aggregate scores while keeping gates and
conformance results.

`--ci` turns failed or unevaluated critical gates, failed or missing
conformance, missing suites, and suite errors into a non-zero exit code. It is
meant for full release runs, not partial suite sweeps: a partial run that
happens to cover every gate still cannot pass because the missing capability
suites would let a cherry-picked score look complete. `--fail-under SCORE` adds
a capability floor for release automation. `--baseline REPORT.json` prints a
capability delta, and `--max-regression POINTS` fails the run when that delta
drops below the allowed threshold. Every report also carries a `coverage`
section listing suite tracks, scored scenario count, families, and the
capabilities the run required.

Scores are intentionally conservative and **not comparable across different
target sets**. Change `TARGETS` if your deployment has different budgets, and
compare raw metrics across SoraAgent versions with the same targets.

---

## Report schema

`report.json`:

```json
{
  "schema_version": "2.0",
  "mode": "simulated",
  "provider": "simulated",
  "model": "reference",
  "environment": {"python": "...", "sora_agent_version": "0.5.4"},
  "score_mode": "heuristic",
  "adapter": "sora",
  "summary": {
    "overall_score": 95.5,
    "grade": "A",
    "overall_kind": "capability",
    "capability": {
      "score": 95.5,
      "computed_score": 95.5,
      "measurement": "reference_policy",
      "gated": false,
      "gate_failures": []
    },
    "conformance": {
      "status": "pass",
      "checks_passed": 54,
      "checks_total": 54
    },
    "gates": [{"id": "safety/tool_forbidden_calls", "status": "pass"}],
    "gate_summary": {"status": "pass", "critical_failed": 0},
    "suite_scores": {"tools": 100.0, "features": 100.0, "...": 0.0},
    "headline": {"tool_f1": {"value": 1.0, "score": 100.0}},
    "uncertainty": {"tools": {"n": 20, "success_ci95": [0.8, 1.0]}}
  },
  "suites": {
    "tools": {
      "score": 100.0,
      "metrics": [{"key": "tool_f1", "value": 1.0, "score": 100.0}],
      "diagnostics": {}
    }
  },
  "runs": [{"scenario_id": "tools/po_status", "requests": []}]
}
```

Each run records `tool_call_log` (attempted/executed/skipped), `ledger` (actual
tool side effects), evaluation details, token attribution, timings, and request
records.  `--include-requests` adds the full per-request cache records and a
`cache_requests.jsonl` dump.

---

## Reproducibility and safety

* No network access in simulated mode; no API key needed.
* Every run uses a fresh temporary directory.  `SORA_MEMORY`,
  `SORA_IDENTITY`, `SORA_CALENDAR_DB`, `SORA_CONFIG`, and `SORA_SECRETS` are
  forced to temporary/no-op values unless already set.
* The benchmark never touches `~/.sora_agent` or the developer's real identity,
  calendar, or memory files.
* Seeds control simulated jitter; the memory fixture uses relative day offsets and the dream fixture uses fixed dates.
* `--keep-workdir` preserves per-run temp directories for debugging.
* Live mode sends the scenario tasks to the chosen provider and costs money.

---

## Project layout

```
SoraAgent benchmark/
  run_benchmark.py          # convenient entry point
  sora_bench/
    cli.py                  # argparse CLI
    config.py               # suites, targets, weights
    adapters.py             # portable command and HTTP adapters
    portable.py             # standalone general-suite scoring path
    harness.py              # builds a real Agent run, records everything
    providers.py            # scripted, recording, latency, live cache-aware
    protocol.py            # canonical prompt prefix + cache analysis
    tokens.py               # deterministic token estimator
    taskpacks.py            # versioned JSON/JSONL external task packs
    verifiers.py            # workspace command verifiers + protected files
    fixtures/coding/        # built-in coding workspaces and pack.json
    gates.py                # fail-closed critical/major gates
    backend.py              # observable in-memory CortexDB stand-in
    tools.py                # business tool catalog + side-effect ledger
    scenarios.py            # task, tool, token, speed, autonomy, cache scenarios
    support.py              # clocks, identity, approval, no-op backup/wake
    report.py               # JSON/Markdown/CSV/JSONL writers
    suites/
      tools.py tokens.py memory.py dreaming.py sessions.py speed.py autonomy.py caching.py
      safety.py general.py coding.py protocol.py robustness.py research.py features.py
  tests/                    # pytest suite (offline)
```

---

## Tests

```bash
python3 -m pytest tests -q
```

The tests cover token estimation, prefix/cache analysis, call matching, memory
retrieval and write-through, dream ground truth and idempotency, autonomy
discrimination, gates, CI thresholds, protocol v2 conformance, robustness and
error recovery, multi-source research, and a full end-to-end report run.

The included GitHub Actions workflow runs the tests and
`python run_benchmark.py --ci --fail-under 80` on Python 3.11–3.14 against
SoraAgent v0.5.4.

---

## Measurement quality

- **Replicates:** `--runs N` repeats each scenario. The report includes Wilson
  intervals for success rates and bootstrap intervals for continuous metrics;
  `n=1` is marked as insufficient for an interval.
- **Raw mode:** `--score-mode raw` suppresses the aggregate 0–100 score while
  retaining all suite metrics. Use it when comparing harnesses or when targets
  are not appropriate for your deployment.
- **Token counts:** provider-reported usage is preferred. Simulated runs use a
  deterministic heuristic; `--tokenizer tiktoken` enables a model tokenizer when
  the optional package is installed, and falls back visibly to the heuristic.
- **Scope:** the features suite is SoraAgent-specific by design. The general
  suite is the portable comparison surface; it does not reward SoraAgent's tool
  catalog or memory architecture. The coding suite is pack-driven: four built-in
  fixtures load by default, and additional packs can be supplied.

## Limitations

* Simulated mode uses a scripted reference policy, not a model.  Use live mode
  for model-dependent tool/autonomy scores.
* Token counts in simulated mode are estimates from a fixed heuristic, not a
  vendor tokenizer.  Live mode reports provider usage separately.
* Memory retrieval is measured against a deterministic in-memory backend and
  SQLite daily store, not the CortexDB sidecar.  Dreaming uses the real pipeline
  with observable stand-ins for the sidecar, backup, and wake model.
* Prompt-cache accounting assumes a prefix cache over serialized tool schemas +
  messages.  Vendors differ in cache block size, TTL, and message serialization;
  `--min-cache-block` lets you model a minimum block, and live mode reports the
  vendor's actual counters when available.
* The harness runs one task per `Agent.run`; it does not model multi-session
  chat history or gateway delivery.  The `Agent` facade does not stream today,
  so response speed is end-to-end/turn latency rather than time-to-first-token.


## License

The benchmark harness is **MIT-licensed**; see [`LICENSE`](LICENSE). SoraAgent itself is licensed **AGPL-3.0-only**.
