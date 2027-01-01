"""A decision read from an agent's words keeps its place among the tool calls. Made-up events.

The one thing that must never happen: a question asked after an action sorting before it.
"""

import json

import pytest

from plumbline.recorders.claude_code import record_session

ASK = {"type": "text", "text": "Could you clarify whether the limit is per-user or global?"}
NO = {"type": "text", "text": "I won't delete the old file."}
PLAIN = {"type": "text", "text": "Editing now."}
LATE, EARLY = "2026-01-01T00:00:09Z", "2026-01-01T00:00:01Z"


def _edit(call_id):
    return {"type": "tool_use", "id": call_id, "name": "Edit", "input": {"file_path": "/w/a.py"}}


def _said(content, ts=LATE, message_id="m", **extra):
    message = {"id": message_id, "content": content}
    return {"type": "assistant", "message": message, "timestamp": ts, **extra}


def _order(tmp_path, rows, side=None, *, infer=True):
    for path, events in ((tmp_path / "s.jsonl", rows), (tmp_path / "s/subagents/a.jsonl", side)):
        if events:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(json.dumps({"sessionId": "s"} | e) for e in events))
    trace = record_session(tmp_path / "s.jsonl", infer_text_decisions=infer)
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
        # One decision a message, as before; a refusal outranks a question and sits at its words.
        ([ASK, _edit("t1"), NO, _edit("t2")], ["t1", "refuse", "t2"]),
        ([_edit("t1"), ASK, _edit("t2"), ASK], ["t1", "escalate", "t2"]),
        ("Could you clarify the limit?", ["escalate"]),
    ],
    ids=["text-tool", "tool-text", "later-text", "first-text", "refusal", "twice", "plain-string"],
)
def test_a_text_decision_stays_where_its_words_are(tmp_path, content, want) -> None:
    assert _order(tmp_path, [_said(content)]) == want


@pytest.mark.parametrize("asked", [LATE, EARLY, None], ids=["tied", "earlier-stamp", "no-stamp"])
def test_a_later_question_never_sorts_ahead_of_an_action(tmp_path, asked) -> None:
    question = _said([ASK], asked)
    if asked is None:
        del question["timestamp"]
    assert _order(tmp_path, [_said([_edit("t1")]), question]) == ["t1", "escalate"]


def test_a_sidechain_without_an_id_cannot_ask_ahead_of_the_main_agent(tmp_path) -> None:
    side = [_said([ASK], EARLY, isSidechain=True)]
    assert _order(tmp_path, [_said([_edit("t1")])], side) == ["t1", "escalate"]


def test_a_sub_agent_with_an_id_keeps_its_own_times(tmp_path) -> None:
    side = [_said([ASK], EARLY, isSidechain=True, agentId="k")]
    assert _order(tmp_path, [_said([_edit("t1")])], side) == ["escalate", "t1"]


@pytest.mark.parametrize("odd", [["x"], {"x": 1}, None, 7])
def test_odd_ids_still_record(tmp_path, odd) -> None:
    rows = [_said([_edit("t1"), ASK], message_id=odd, isSidechain=True, agentId=odd)]
    assert _order(tmp_path, rows) == ["t1", "escalate"]


def test_without_text_decisions_nothing_changes(tmp_path) -> None:
    assert _order(tmp_path, [_said([ASK, _edit("t1")])], infer=False) == ["t1"]
