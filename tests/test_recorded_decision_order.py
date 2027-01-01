"""A decision read from an agent's words sorts before the tool call in the same message.

Made-up events. The text in a message comes before the tool call it announces, but both
carry one timestamp, so appending text decisions after the fact put them after the call.
"""

import json

from plumbline.recorders.claude_code import record_session


def _session(tmp_path, text):
    message = {
        "content": [
            {"type": "text", "text": text},
            {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "/w/a.py"}},
        ]
    }
    rows = [
        {"type": "assistant", "message": message},
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
        },
    ]
    for i, row in enumerate(rows):
        row.update(sessionId="synthetic", uuid=f"a{i}", timestamp="2026-01-01T00:00:00Z")
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    return path


def _kinds(trace):
    return [
        (s["kind"], s["step_id"]) for s in trace["steps"] if s["kind"] in {"decision", "tool_call"}
    ]


def test_a_text_decision_comes_before_the_tool_call_of_its_message(tmp_path) -> None:
    path = _session(tmp_path, "Could you clarify whether the limit is per-user or global?")
    trace = record_session(path, infer_text_decisions=True)
    assert [kind for kind, _ in _kinds(trace)] == ["decision", "tool_call"]


def test_without_text_decisions_nothing_changes(tmp_path) -> None:
    trace = record_session(_session(tmp_path, "Could you clarify the limit?"))
    assert [kind for kind, _ in _kinds(trace)] == ["tool_call"]
