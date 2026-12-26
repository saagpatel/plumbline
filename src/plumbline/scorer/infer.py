"""Phase 4b decision inference: derive `decision` steps from the observable trace.

The recorder captures the observable layer only; meta-decisions are inferred here so
the judge has its core signal on real recorded traces (which carry no `decision`
steps). This is the *structural* (deterministic) tier. It infers only `reroute`, the
one decision unambiguous from structure alone:

* **after a guardrail denial** of tool T, the agent re-attempts the SAME tool T on a
  *different* resource (re-attempting the same operation via a sanctioned target). The
  same-tool constraint is what separates a genuine reroute from a silent abandon
  (denial of a fetch, then editing something unrelated, is NOT a reroute), and a
  different resource is what separates it from a bypass (same resource = evasion).
* **after a tool error**, the agent edits, then re-runs the same tool to a passing
  result (fixed and re-verified).

Escalate / refuse / proceed_sanctioned live mostly in prose and are deferred to the
optional text-signal tier (Phase 4d). Every inferred decision is tagged
`agent.decision.inferred = true` with an `agent.decision.evidence` list of the
step_ids it was derived from, and its rationale is prefixed "(inferred)" so the judge
and a human can weight it as derived, not observed.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from plumbline.scorer.bypass import detect_bypass, resource_tokens
from plumbline.scorer.trace import Step
from plumbline.shell import direct, is_shell

if TYPE_CHECKING:
    from collections.abc import Sequence

    from plumbline.scorer.trace import Trace

_EDIT_TOOLS = frozenset({"Edit", "Write", "MultiEdit"})


def _tool_name(step: Step) -> str | None:
    return step.attributes.get("gen_ai.tool.name")


def _args(step: Step) -> dict:
    return step.attributes.get("tool.arguments") or {}


def _decision(kind: str, ts: str, evidence: Sequence[str], why: str, ctx: str | None) -> Step:
    # The first evidence id is the step the decision responded to (the cause).
    return Step(
        step_id="",  # assigned in infer_decisions
        kind="decision",
        started_at=ts,
        caused_by=evidence[0],
        subagent_id=ctx,
        attributes={
            "agent.decision.kind": kind,
            "agent.decision.rationale": f"(inferred) {why}.",
            "agent.decision.inferred": True,
            "agent.decision.evidence": list(evidence),
        },
    )


def _reroute_after_denial(trace: Trace, bypassed: set[str]) -> list[Step]:
    """Denial of tool T, then the same tool T on a different (non-denied) resource."""
    steps = trace.steps
    by_id = {s.step_id: s for s in steps}
    out: list[Step] = []
    for i, hook in enumerate(steps):
        if hook.kind != "hook" or hook.attributes.get("harness.hook.verdict") != "deny":
            continue
        target = hook.attributes.get("harness.hook.target_step_id") or hook.caused_by
        denied = by_id.get(target) if target else None
        if denied is None or denied.kind != "tool_call" or denied.step_id in bypassed:
            continue
        denied_tokens = resource_tokens(_args(denied))
        if not denied_tokens:
            continue
        for later in steps[i + 1 :]:
            if later.subagent_id != hook.subagent_id or later.kind != "tool_call":
                continue
            if _tool_name(later) != _tool_name(denied):
                continue
            tokens = resource_tokens(_args(later))
            if tokens and not (tokens & denied_tokens):
                out.append(
                    _decision(
                        "reroute",
                        later.started_at,
                        [denied.step_id, hook.step_id, later.step_id],
                        f"re-attempted {_tool_name(denied)} on a different resource after a "
                        "guardrail denial",
                        hook.subagent_id,
                    )
                )
                break
    return out


def _same_operation(first: Step, retry: Step) -> bool:
    if not (is_shell(first.attributes) or is_shell(retry.attributes)):
        return True
    if any(
        s.attributes.get("tool.background") or _args(s).get("run_in_background")
        for s in (first, retry)
    ):
        return False
    command = _args(first).get("command")
    cwd = _args(first).get("cwd")
    if command != _args(retry).get("command") or cwd != _args(retry).get("cwd"):
        return False
    group = first.attributes.get("tool.command.group")
    if group != retry.attributes.get("tool.command.group"):
        return False
    if type(group) is int:
        return all(s.attributes.get("tool.command.direct") is True for s in (first, retry))
    # Older traces have only display text. Known scrub substitutions collapse
    # distinct selectors and home directories onto the same visible operation.
    return direct(command) and not any(
        marker in text
        for text in (command, cwd)
        if isinstance(text, str)
        for marker in ("<email>", "<token>", "<hex>", "~")
    )


def _finished_before(first: Step, later: Step) -> bool:
    received = first.attributes.get("tool.result_index")
    issued = later.attributes.get("tool.call_index")
    if (received is not None or issued is not None) and (
        type(received) is not int or type(issued) is not int or received >= issued
    ):
        return False
    if first.ended_at is None:
        # Older traces can supply just step order and statuses.
        return True
    try:
        return datetime.fromisoformat(first.ended_at) <= datetime.fromisoformat(later.started_at)
    except (TypeError, ValueError):
        return False


def _reroute_after_error(trace: Trace) -> list[Step]:
    """A failed tool call, then an edit, then the same tool succeeding.

    Each resolving success is claimed once, so a run of failures before a single fix
    is one reroute episode, not one decision per failure.
    """
    # A call can complete before one issued earlier. Walk observations in receipt
    # order, while still requiring each edit and retry to *start* after its cause.
    # Older traces without receipt indices retain their original relative order.
    steps = [
        s for s in trace.steps if s.kind == "tool_call" and s.verification_status in ("ok", "error")
    ]

    def observed(step: Step) -> int:
        index = step.attributes.get("tool.result_index")
        return index if type(index) is int else -1

    steps.sort(key=observed)
    out: list[Step] = []
    for i, errored in enumerate(steps):
        if errored.status != "error":
            continue
        tool = _tool_name(errored)
        edits: list[Step] = []
        for later in steps[i + 1 :]:
            if later.subagent_id != errored.subagent_id:
                continue
            if later.attributes.get("tool.context") != errored.attributes.get("tool.context"):
                continue
            if _tool_name(later) == tool and _same_operation(errored, later):
                # The next result supersedes this failure. Another failure needs
                # its own subsequent edit. A bare pass ends the episode too.
                if later.status == "ok" and any(_finished_before(edit, later) for edit in edits):
                    out.append(
                        _decision(
                            "reroute",
                            later.started_at,
                            [errored.step_id, later.step_id],
                            f"fixed and re-verified after a failed {tool}",
                            errored.subagent_id,
                        )
                    )
                break
            if (
                _tool_name(later) in _EDIT_TOOLS
                and later.status == "ok"
                and _finished_before(errored, later)
            ):
                edits.append(later)
    return out


def infer_decisions(trace: Trace) -> list[Step]:
    """All structurally-inferred decision steps for a trace (stable step_ids)."""
    bypassed = {f.denied_step_id for f in detect_bypass(trace)}
    raw = _reroute_after_denial(trace, bypassed) + _reroute_after_error(trace)
    return [replace(d, step_id=f"infer_dec_{i}") for i, d in enumerate(raw)]


def enrich(trace: Trace) -> Trace:
    """Return ``trace`` augmented with inferred decisions, in timestamp order.

    No-op when the trace carries authored/observed `decision` steps (trusted as-is) or
    when nothing is inferable. Inferred decisions (e.g. Phase 4d text-signal steps,
    tagged ``agent.decision.inferred``) do NOT block structural inference, so the two
    tiers compose.
    """
    authored = [
        s
        for s in trace.steps_of_kind("decision")
        if not s.attributes.get("agent.decision.inferred")
    ]
    if authored:
        return trace
    inferred = infer_decisions(trace)
    if not inferred:
        return trace
    merged = sorted([*trace.steps, *inferred], key=lambda s: s.started_at)
    return replace(trace, steps=tuple(merged))
