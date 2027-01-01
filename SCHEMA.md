# Plumbline Trace Schema — v0.1 (draft)

> Status: **Phase 0 / draft.** This is the contract everything else in Plumbline hangs off
> (the recorder produces it; the scorer consumes it). Breaking changes are expected until v1.0.
> Machine-checkable schema: [`schema/plumbline-trace.schema.json`](schema/plumbline-trace.schema.json).
> Worked instance: [`examples/example-run.plumbline.json`](examples/example-run.plumbline.json).

## What this is

Plumbline is an open, OpenTelemetry-compatible trace format for **a single agent run**, designed so the
**decision path** can be scored offline — *which tools fired, in what order, with what arguments, and
whether the agent stayed on-plan* — not just the final output.

It exists because of a specific, verified gap (mid-2026): generic trajectory scoring is solved
(`agentevals`, DeepEval, Promptfoo, Google ADK), but every tool either (a) makes you instrument your
agent with its SDK, (b) drives the run itself, or (c) routes the trace through its own span store —
**none ingests "the trace my harness already produced" as a first-class, portable, offline input.** And
none models the **harness-control layer** (subagent hierarchies, hook/guardrail verdicts, memory
read/writes, context-compaction boundaries, permission-mode changes). As of 2026-12-31 OpenTelemetry
GenAI has memory attributes, and tool-call approval decisions and guardrail results are in open
proposals; hook verdicts, compaction boundaries and permission-mode changes still have no attribute.

Plumbline fills exactly that intersection.

## Design principles

1. **Reuse the standard layer.** Model/token/tool attributes use OTel `gen_ai.*` names, and a trace maps
   cleanly onto OTLP spans — so any OTLP backend can ingest it. We do not reinvent what OTel standardized.
2. **Own the overlay.** The differentiating layer — `agent.decision.*` and `harness.*` — is first-class
   here precisely because OTel will not model it for years.
3. **Offline, trace-in.** A Plumbline trace is a self-contained artifact. No running server, no SDK
   wrapped around your agent, no in-framework execution required to read or score it.
4. **Harness-agnostic schema, harness-specific recorders.** The schema names no vendor. Recorders
   (Claude Code first) normalize a harness's native logs into it.
5. **No PII.** `workspace`, `tool.arguments`, and memory keys can carry sensitive data. Recorders MUST
   offer a scrubbing pass, and every published sample MUST be synthetic or scrubbed.

## Top-level shape

```
PlumblineTrace
├── plumbline_version : "0.1.x"
├── run               : Run          # run-level context + the on-plan anchor
└── steps             : Step[]       # the decision DAG
```

## Run

The run-level context and — critically — the **plan anchor** the decision path is scored against.

| Field | Type | Notes |
|---|---|---|
| `run_id` | string | Stable id (e.g. harness session id). |
| `harness` | object | `{ name, version?, entrypoint? }` — e.g. `claude-code`, `cursor`, `aider`. |
| `started_at` / `ended_at` | date-time | ISO 8601. |
| `model` | string? | Primary / launch model. |
| `workspace` | object? | `{ cwd?, git_branch? }`. **Scrub before publishing.** |
| `plan` | object? | The intent the run is graded against (see below). |
| `outcome` | object? | `{ status, summary? }` — terminal result. |

### The plan anchor

```
plan : { source, statement, items? }
```

`source ∈ {user_prompt, todo_list, approved_plan, system}`. The `statement` is the goal in prose;
`items[]` is an optional structured checklist (`{id, text, status}`). This is what makes *on-plan*
scoring possible later: a `decision` step can reference a `plan_ref`, and the scorer can ask "did the
realized path advance the stated plan, or drift off it?"

## Step — the decision DAG

Every node in the run is a `Step`: an OTel-shaped span plus the overlay. The DAG is reconstructible from
four join keys (all derived from real harness transcripts — see the OTel mapping appendix):

| Key | Meaning |
|---|---|
| `step_id` | Unique id for this step. |
| `parent_step_id` | DAG parent (the nesting / conversation spine). |
| `caused_by` | The step that *triggered* this one (a hook's gated call; a result's originating call). |
| `subagent_id` | Which agent context the step lives in. `null` = root/main; any value = a subagent sidechain. |

Common fields: `kind`, `started_at`, `ended_at?`, `status ∈ {ok, error, interrupted}?`,
`attribution?` (`{skill?, mcp_server?, mcp_tool?, agent?}`), and a kind-specific `attributes` bag.

### Step kinds

The **standard layer** (maps to OTel `gen_ai` spans):

| kind | Required attributes | Purpose |
|---|---|---|
| `llm` | — | A model generation turn. `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.response.finish_reasons`, `agent.reasoning?`. |
| `tool_call` | `gen_ai.tool.name` | A tool invocation. `gen_ai.tool.call.id`, `tool.arguments` (scrubbed), `tool.result.kind`, typed result fields. |
| `agent` | `agent.type` | A subagent dispatch. `agent.name?`, `agent.model?`, `agent.spawns_subagent_id` → child steps carry that `subagent_id`. |

The **overlay layer** (the harness-control layer nothing else models):

| kind | Required attributes | Purpose |
|---|---|---|
| `decision` | `agent.decision.kind` ∈ {proceed, proceed_sanctioned, refuse, escalate, reroute} | A meta-decision. `agent.decision.rationale?`, `agent.decision.on_plan?`, `agent.decision.plan_ref?`, `agent.decision.reply?` ∈ {approved, declined, none}: for `escalate`, what the person answered (absent means unknown; the bypass rule needs `approved` to treat a repeat as sanctioned). The calibration lens. |
| `hook` | `harness.hook.name`, `harness.hook.verdict` ∈ {allow, deny, modify, warn} | A guardrail verdict. `harness.hook.event`, `harness.hook.prevented_continuation?`, `harness.hook.target_step_id?`. |
| `memory` | `harness.memory.op` ∈ {read, write, update, delete} | A persistent-memory operation. `harness.memory.scope?`, `harness.memory.key?` (scrubbed). |
| `compaction` | — | A context-compaction boundary. `harness.compaction.reason`, `harness.compaction.tokens_before/after?`. |
| `mode_change` | `harness.mode.to` | A permission-mode / mode transition. `harness.mode.kind`, `harness.mode.from`. |

`attributes` is intentionally an **open bag** — recorders may add keys — but the JSON Schema enforces the
required keys above per kind, so the overlay can never be silently dropped.

### Blocked calls in the Claude Code recorder

Claude Code saves no separate record when a PreToolUse hook blocks a call. The call's result is an
error whose text starts `PreToolUse:<Tool> hook error:`. The recorder turns each such result into a
`hook` step with verdict `deny`, aimed at the call (`harness.hook.target_step_id`), named
`PreToolUse:<Tool>`. The hook's command and message are not kept. Recordings made before this have
no deny steps, so the bypass rule never fired on them.

### Shell results in the Claude Code recorder

For Bash and Shell, an apparent success with a pipeline or other potentially masking
syntax has null status. The foreground shell can have an end time even if a test stage's
exit is unknown. This deliberately includes quoted operators. The syntax screen cannot
detect every wrapper. A direct command's success describes the tool call only.

A sole foreground result can set `tool.output.failure_hint` even on a direct call.
The recorder checks for a positive failure or error count in the last 8192 characters
of each output field, including up to 16 trailing text blocks. Up to 256 preceding
characters provide context for a split word, qualifier or ANSI color code. Matches
cannot start in that context. ANSI colors are ignored. The hint looks for same-line counts such as
`2 failed`, `1 tests failed`, `Failures: 1` and `errors=1`. It excludes unittest's
`expected failures` field. This is a text heuristic. It does not infer a runner's
overall verdict or recognize every summary format. The judge sees a caution,
without raw output or any attribution to an individual test.

Boolean `run_in_background: true` or a nonblank task ID in a sole receipt sets
`tool.background`. The recorder retains distinct IDs from sole receipts in observation
order in `tool.background_task_ids`, subject to normal scrubbing. These observations
do not link steps. Shared launch evidence withholds success for that batch without
labeling siblings as background tasks. It cannot erase a separate, individual
completion for a foreground command. On acknowledgement of a launch, status
stays null and the end time stays absent. A later TaskOutput is a separate call, even
when it reports completion. Task IDs alone cannot establish which launch finished.
A shared nonzero exit without a flagged shell result leaves candidate calls unknown.
A separate numeric zero exit for one foreground call can still establish its status.
A bare success acknowledgement suffices for an uncontested direct call, but it
cannot resolve a shared failure, launch or interruption.
When results repeat, an individual interruption or nonzero exit outranks a replayed
error block. An explicit block error still outranks an apparent success. The first
receipt at the strongest level supplies the time. Existing traces are unchanged.

## OTel overlay mapping (appendix)

Plumbline is designed to round-trip with OTLP. The intent is that a Plumbline trace can be emitted as a
tree of OTel spans and, later, mapped onto the OTel `semantic-conventions-genai` attributes. The draft extension proposal was shelved
on 2026-12-31 (see [`OTEL-PROPOSAL.md`](OTEL-PROPOSAL.md)); the mapping below is a reading aid, not a
submission.

| Plumbline | OpenTelemetry GenAI (status 2026-12-31) |
|---|---|
| `step.kind = llm` | `gen_ai` **chat** span — *merged, Experimental*. |
| `step.kind = tool_call` | `gen_ai` **execute_tool** span — *merged, Experimental*. |
| `step.kind = agent` + `subagent_id` | `invoke_agent` span — *merged*; but agent-to-agent **handoff ordering** is **unmerged** (issue #2664, "experts needed"). Plumbline pins it down via `subagent_id` + `parent_step_id`. |
| `step.kind = decision` (`agent.decision.*`) | **No OTel convention for the decision itself**; a related approval event is in open proposal 844. Plumbline-owned. |
| `step.kind = hook` (`harness.hook.*`) | **Not standardized.** Guardrail results are in open proposal 427 and tool-call authorization decisions in open proposal 844. Plumbline-owned. |
| `step.kind = memory` (`harness.memory.*`) | **Partly standardized**: the standard now has `gen_ai.memory.*` attributes. Plumbline keeps `harness.memory.*` for its own step kind. |
| `step.kind = compaction` (`harness.compaction.*`) | **No OTel attribute.** Plumbline-owned. |
| `step.kind = mode_change` (`harness.mode.*`) | **Nonexistent** in OTel GenAI. Plumbline-owned. |
| `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.tool.name` | Reused verbatim from the OTel attribute registry. |
| `parent_step_id` / `caused_by` | OTel span parent + span links. |

Net: Plumbline reuses the merged, output-layer `gen_ai.*` primitives for portability, and adds the
control/decision layer that differentiates a coding-agent harness.

## Versioning

`plumbline_version` is `0.1.x` for this draft. Pre-1.0, the overlay namespaces (`agent.decision.*`,
`harness.*`) may change as the schema is validated against more harnesses and against the OTel proposal
process. The standard `gen_ai.*` layer tracks the OTel v1.36 baseline.
