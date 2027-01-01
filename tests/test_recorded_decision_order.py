"""A decision read from words sits among its own message's calls as written. Made-up events."""

import json

import pytest

from plumbline.recorders.claude_code import record_session

ASK = {"type": "text", "text": "Could you clarify the limit?"}


def _edit(call_id):
    return {"type": "tool_use", "id": call_id, "name": "Edit", "input": {}}


@pytest.mark.parametrize("stamp", [9, 1], ids=["stamped-later", "stamped-earlier"])
@pytest.mark.parametrize(
    ("content", "want"),
    [([ASK, _edit("b")], ["textdec_1", "b"]), ([_edit("b"), ASK], ["b", "textdec_1"])],
    ids=["ask-first", "act-first"],
)
def test_order_inside_one_message(tmp_path, stamp, content, want) -> None:
    rows = [
        {"type": "assistant", "timestamp": f"2026-01-01T00:00:0{at}Z", "message": {"content": said}}
        for at, said in ((5, [_edit("a")]), (stamp, content))
    ]
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    steps = record_session(path, infer_text_decisions=True)["steps"]
    own = [s["step_id"] for s in steps if s["step_id"] in ("b", "textdec_1")]
    assert own == want
    assert [s["started_at"] for s in steps] == sorted(s["started_at"] for s in steps)
