"""Allocate export IDs after matching raw call IDs within their source streams."""

from __future__ import annotations

from collections import Counter
from typing import Any

from plumbline.scrub import scrub_text

Obj = dict[str, Any]


def _assign_ids(steps: list[Obj], *, scrub: bool) -> None:
    """Reserve the final display names, including already-present synthetic names."""
    labels = [s["step_id"] if isinstance(s.get("step_id"), str) else "" for s in steps]
    counts = Counter(scrub_text(s) if scrub else s for s in labels)
    sequence = 0
    for step, raw in zip(steps, labels, strict=True):
        label = scrub_text(raw) if scrub else raw
        if label.strip() and counts[label] == 1:
            continue
        while f"step-{sequence}" in counts:
            sequence += 1
        step["step_id"] = f"step-{sequence}"
        sequence += 1


def link_steps(
    indexed: list[tuple[Obj, int]],
    events: list[Obj],
    scopes: dict[int, int],
    tools: dict[tuple[int, str], tuple[int, Obj] | None],
    *,
    scrub: bool,
) -> None:
    """Resolve edges using source identity, never a globally last-seen call."""
    _assign_ids([s for s, _ in indexed], scrub=scrub)
    by_event = {
        idx: s["step_id"]
        for s, idx in indexed
        if s["kind"] in ("llm", "hook", "compaction", "mode_change")
    }
    parents: dict[tuple[int, str], int | None] = {}
    for i, ev in enumerate(events):
        uid = ev.get("uuid")
        if isinstance(uid, str) and uid.strip():
            key = (scopes[i], uid)
            parents[key] = None if key in parents else i

    for step, idx in indexed:
        ctx = scopes[idx]
        parent = step.get("parent_step_id")
        if parent is not None:
            origin = parents.get((ctx, parent)) if isinstance(parent, str) else None
            step["parent_step_id"] = (
                by_event.get(origin) if origin is not None and origin < idx else None
            )
        attrs = step["attributes"]
        if step["kind"] == "hook":
            target = attrs.pop("harness.hook.target_step_id", None)
            call = tools.get((ctx, target)) if isinstance(target, str) else None
            step.pop("caused_by", None)
            if call and call[0] < idx:
                step["caused_by"] = call[1]["step_id"]
                attrs["harness.hook.target_step_id"] = call[1]["step_id"]
        elif step["kind"] == "decision":
            step["caused_by"] = by_event[idx]
            attrs["agent.decision.evidence"] = [by_event[idx]]
