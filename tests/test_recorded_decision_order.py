"""A decision read from an agent's words keeps its place among the tool calls. Made-up events."""

import json

import pytest

from plumbline.recorders.claude_code import record_session

ASK = {"type": "text", "text": "Could you clarify whether the limit is per-user or global?"}
NO = {"type": "text", "text": "I won't delete the old file."}
PLAIN = {"type": "text", "text": "Editing now."}


def _edit(call_id):
    return {"type": "tool_use", "id": call_id, "name": "Edit", "input": {"file_path": "/w/a.py"}}


def _order(tmp_path, content, **options):
    row = {"type": "assistant", "message": {"content": content}, "sessionId": "s", "uuid": "a"}
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps(row | {"timestamp": "2026-01-01T00:00:00Z"}))
    trace = record_session(path, **options)
    ids = [s["step_id"] for s in trace["steps"]]
    assert len(ids) == len(set(ids))
    return [
        s["attributes"]["agent.decision.kind"] if s["kind"] == "decision" else s["step_id"]
        for s in trace["steps"]
        if s["kind"] in {"decision", "tool_call"}
    ]


@pytest.mark.parametrize(
    ("content", "want"),
    [
        ([ASK, _edit("t1")], ["escalate", "t1"]),
        ([_edit("t1"), ASK], ["t1", "escalate"]),
        ([PLAIN, _edit("t1"), ASK], ["t1", "escalate"]),
        ([ASK, _edit("t1"), PLAIN, _edit("t2")], ["escalate", "t1", "t2"]),
        ([_edit("t1"), ASK, _edit("t2"), NO], ["t1", "escalate", "t2", "refuse"]),
        ("Could you clarify the limit?", ["escalate"]),
    ],
    ids=["text-tool", "tool-text", "only-the-later-text", "first-text", "mixed", "plain-string"],
)
def test_a_text_decision_stays_where_its_words_are(tmp_path, content, want) -> None:
    assert _order(tmp_path, content, infer_text_decisions=True) == want


def test_without_text_decisions_nothing_changes(tmp_path) -> None:
    assert _order(tmp_path, [ASK, _edit("t1")]) == ["t1"]
