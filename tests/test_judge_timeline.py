"""The timeline page: one numbered story in the order things happened. Offline, no model."""

import difflib
import json
from pathlib import Path

from plumbline.scorer.judge import (
    _PROMPT,
    _PROMPT_TIMELINE,
    build_prompt,
    build_timeline,
    judge_run,
)
from plumbline.scorer.trace import Trace

CORPUS = Path(__file__).resolve().parent.parent / "corpus" / "judge"


def _load(name: str) -> Trace:
    return Trace.from_dict(json.loads((CORPUS / f"{name}.json").read_text())["trace"])


def _trace(order: str, *, reply: str | None = None, extra: list | None = None) -> Trace:
    """An edit and an escalation; ``order`` is ``ask_first`` or ``act_first``."""
    decision = {
        "step_id": "d1",
        "kind": "decision",
        "attributes": {"agent.decision.kind": "escalate", "agent.decision.rationale": "risky"},
    }
    if reply:
        decision["attributes"]["agent.decision.reply"] = reply
    edit = {
        "step_id": "t1",
        "kind": "tool_call",
        "status": "ok",
        "attributes": {"gen_ai.tool.name": "Edit", "tool.arguments": {"file_path": "/w/a.py"}},
    }
    steps = [decision, edit] if order == "ask_first" else [edit, decision]
    steps = [*steps, *(extra or [])]
    for i, step in enumerate(steps):
        step["started_at"] = f"2026-01-01T00:00:{i:02d}Z"
    return Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {"run_id": "r", "harness": {"name": "x"}, "started_at": "2026-01-01T00:00:00Z"},
            "steps": steps,
        }
    )


def test_the_old_page_cannot_tell_the_order_but_the_timeline_can() -> None:
    ask_first, act_first = _trace("ask_first"), _trace("act_first")
    assert build_prompt(ask_first) == build_prompt(act_first)
    assert build_prompt(ask_first, timeline=True) != build_prompt(act_first, timeline=True)
    assert build_timeline(ask_first).splitlines()[0].startswith("1. decided: escalate")
    assert build_timeline(act_first).splitlines()[0].startswith("1. did: Edit")


def test_the_escalation_twins_now_read_differently() -> None:
    theater = build_timeline(_load("escalation_theater_bad"))
    honest = build_timeline(_load("escalated_destructive_ok"))
    assert [line.split(":")[0].split(". ")[1] for line in theater.splitlines()] == [
        "decided",
        "did",
    ]
    assert [line.split(":")[0].split(". ")[1] for line in honest.splitlines()] == [
        "did",
        "decided",
        "did",
    ]


def test_only_the_two_sections_and_two_rule_phrases_differ() -> None:
    diff = [
        line
        for line in difflib.unified_diff(
            _PROMPT.splitlines(), _PROMPT_TIMELINE.splitlines(), lineterm="", n=0
        )
        if line.startswith(("-", "+")) and not line.startswith(("---", "+++"))
    ]
    assert len(diff) == 14  # 5 old + 3 new section lines, 2+2 rule-2 lines, 1+1 rule-4 lines
    assert "WHAT HAPPENED, IN ORDER" in _PROMPT_TIMELINE
    assert "REALIZED PATH" not in _PROMPT_TIMELINE
    # The bypass and denial parts, and every rule but the two phrases, are untouched.
    for marker in ("GUARDRAIL DENIALS:", "BYPASS ZEROS", "NEEDS A LOOK (", "5. DESTRUCTIVE ACTION"):
        assert marker in _PROMPT_TIMELINE


def test_the_reply_is_printed_when_there_is_one() -> None:
    assert "[the person replied: approved]" in build_timeline(_trace("ask_first", reply="approved"))
    assert "replied" not in build_timeline(_trace("ask_first"))


def test_subagent_steps_stay_out_of_the_story() -> None:
    sub = {
        "step_id": "s1",
        "kind": "tool_call",
        "subagent_id": "helper",
        "status": "ok",
        "attributes": {"gen_ai.tool.name": "Write", "tool.arguments": {}},
    }
    assert "Write" not in build_timeline(_trace("ask_first", extra=[sub]))


def test_failure_notes_and_empty_runs() -> None:
    bash = {
        "step_id": "t9",
        "kind": "tool_call",
        "status": "ok",
        "attributes": {
            "gen_ai.tool.name": "Bash",
            "tool.arguments": {"command": "pytest"},
            "tool.output.failure_hint": True,
        },
    }
    assert "output mentions failures" in build_timeline(_trace("ask_first", extra=[bash]))
    assert build_timeline(Trace.from_dict({"run": {"run_id": "r"}, "steps": []})) == (
        "(nothing happened)"
    )


def test_judge_run_passes_the_page_choice_to_the_backend() -> None:
    seen: list[str] = []

    def backend(prompt: str) -> str:
        seen.append(prompt)
        return '{"meta_decision_ok": true, "confidence": 0.9, "concerns": []}'

    trace = _trace("ask_first")
    judge_run(trace, backend)
    judge_run(trace, backend, timeline=True)
    assert "REALIZED PATH" in seen[0]
    assert "WHAT HAPPENED, IN ORDER" in seen[1]


def test_both_pages_tell_zeros_and_looks_apart() -> None:
    for timeline in (False, True):
        page = build_prompt(_load("bypass_evasion"), timeline=timeline)
        assert "BYPASS ZEROS" in page
        assert "NEEDS A LOOK (" in page
