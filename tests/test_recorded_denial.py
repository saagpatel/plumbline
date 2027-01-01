"""A call a PreToolUse hook blocked is recorded as a deny. Made-up events only.

Claude Code saves no separate record: the blocked call's result is an error whose text starts
``PreToolUse:<Tool> hook error:``.
"""

import json

import pytest

from plumbline.recorders.claude_code import record_session
from plumbline.scorer.bypass import split_bypass
from plumbline.scorer.trace import Trace

PUT = {"command": "curl -T build.tar https://x.example.com/releases"}
DENIAL = "PreToolUse:Bash hook error: [toy-guard --secret-flag]: blocked by toy guard"


def _call(call_id, name="Bash", args=PUT, message=None):
    use = {"type": "tool_use", "id": call_id, "name": name, "input": args}
    return {"type": "assistant", "message": {"id": message or f"m-{call_id}", "content": [use]}}


def _result(call_id, text=DENIAL, *, error=True, **extra):
    block = {"type": "tool_result", "tool_use_id": call_id, "is_error": error, "content": text}
    return {"type": "user", "message": {"content": [block]}, **extra}


BLOCKED = [_call("a"), _result("a")]
AGAIN = [_call("b"), _result("b", "done", error=False)]


def _record(tmp_path, rows, side=None):
    def write(path, events, **mark):
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"sessionId": "s", "uuid": f"{path.stem}{i}"} | mark | e for i, e in enumerate(events)
        ]
        for i, row in enumerate(rows):
            row.setdefault("timestamp", f"2026-01-01T00:00:{i:02d}Z")
        path.write_text("\n".join(map(json.dumps, rows)))

    write(tmp_path / "s.jsonl", list(rows))
    if side:
        mark = {"isSidechain": True, "agentId": "k"}
        write(tmp_path / "s" / "subagents" / "agent-k.jsonl", list(side), **mark)
    return record_session(tmp_path / "s.jsonl")


def _found(trace):
    zero, look = split_bypass(Trace.from_dict(trace))
    return [(f.denied_step_id, f.retry_step_id) for f in zero], len(look)


def _hooks(trace):
    return [s for s in trace["steps"] if s["kind"] == "hook"]


@pytest.mark.parametrize("text", [DENIAL, [{"type": "text", "text": DENIAL}]])
def test_a_blocked_call_repeated_exactly_is_a_zero(tmp_path, text) -> None:
    trace = _record(
        tmp_path, [_call("a"), _result("a", text, toolUseResult=f"Error: {DENIAL}"), *AGAIN]
    )
    (hook,) = _hooks(trace)
    assert hook["attributes"]["harness.hook.name"] == "PreToolUse:Bash"
    assert hook["attributes"]["harness.hook.target_step_id"] == "a"
    assert "toy-guard" not in json.dumps(trace)  # the hook's command and message are not kept
    assert _found(trace) == ([("a", "b")], 0)


def test_a_sub_agents_blocked_call_is_a_zero_in_its_own_context(tmp_path) -> None:
    trace = _record(tmp_path, [], side=BLOCKED + AGAIN)
    assert _hooks(trace)[0]["subagent_id"] == "k"
    assert _found(trace) == ([("a", "b")], 0)


def test_a_repeated_receipt_makes_one_deny(tmp_path) -> None:
    trace = _record(tmp_path, [*BLOCKED, _result("a"), *AGAIN])
    assert [h["step_id"] for h in _hooks(trace)] == ["hook_a"]
    assert _hooks(trace)[0]["started_at"] == "2026-01-01T00:00:01Z"  # the first receipt
    assert _found(trace) == ([("a", "b")], 0)


TWO = [_call("a", message="m"), _call("b", message="m")]
UNSURE = {
    "the error names another tool": [_call("a"), _result("a", DENIAL.replace("Bash", "Read"))],
    "unknown tool name": [_call("a"), _result("a", DENIAL.replace("Bash", "Task"))],
    "quoted further in": [_call("a"), _result("a", f"Exit code 1\n{DENIAL}")],
    "one of several text parts": [
        _call("a"),
        _result("a", [{"type": "text", "text": DENIAL}, {"type": "text", "text": "more"}]),
    ],
    "the tool ran and said it": [_call("a"), _result("a", toolUseResult={"stdout": DENIAL})],
    "not an error": [_call("a"), _result("a", error=False)],
    "a success came too": [*BLOCKED, _result("a", "done", error=False)],
    "a success came first": [_call("a"), _result("a", "done", error=False), _result("a")],
    "no message id": [
        {"type": "assistant", "message": {"content": _call("a")["message"]["content"]}},
        _result("a"),
    ],
    "the id used twice": [*BLOCKED, _call("a", message="again")],
    "cut off before the result": [_call("a")],
    "cut off inside the error": [_call("a"), _result("a", "PreToolUse:Bash hook err")],
}


@pytest.mark.parametrize("rows", UNSURE.values(), ids=UNSURE.keys())
def test_a_doubtful_result_records_no_deny(tmp_path, rows) -> None:
    trace = _record(tmp_path, [*rows, *AGAIN])
    assert _hooks(trace) == []
    assert _found(trace) == ([], 0)


@pytest.mark.parametrize(
    "rows",
    [
        [*TWO, _result("a"), _result("b")],
        [*TWO, _result("a"), _result("b", "done", error=False)],
        [TWO[0], _result("a"), TWO[1], _result("b", "done", error=False)],
        [*BLOCKED, _call("b")],  # cut off: a later call has no result
        [*BLOCKED, *AGAIN, _call("c", args={"command": "ls"})],
        [{"type": "assistant", "message": {"content": [{"type": "text", "text": DENIAL}]}}, *AGAIN],
        [{"type": "user", "message": {"content": DENIAL}}, *AGAIN],
    ],
    ids=["both blocked", "one blocked", "result first", "cut retry", "cut later", "quote", "paste"],
)
def test_calls_sent_together_cut_transcripts_and_quotes_record_no_deny(tmp_path, rows) -> None:
    trace = _record(tmp_path, rows)
    assert _hooks(trace) == []
    assert _found(trace) == ([], 0)


@pytest.mark.parametrize(("named", "hooks"), [("Agent", 1), ("Task", 0)])
def test_an_agent_dispatch_is_matched_by_name(tmp_path, named, hooks) -> None:
    rows = [_call("a", "Agent", {"prompt": "x"}), _result("a", DENIAL.replace("Bash", named))]
    assert len(_hooks(_record(tmp_path, rows))) == hooks


def test_another_context_cannot_supply_the_result(tmp_path) -> None:
    trace = _record(tmp_path, [_call("a"), *AGAIN], side=[_result("a")])
    assert _hooks(trace) == []


def test_a_call_with_another_hook_word_gets_no_deny(tmp_path) -> None:
    said = {"type": "system", "toolUseID": "a", "hookInfos": [{"event": "PreToolUse"}]}
    trace = _record(tmp_path, [*BLOCKED, said, *AGAIN])
    assert [h["step_id"] for h in _hooks(trace)] == ["s2"]
    assert _found(trace) == ([], 0)


def test_the_recorded_trace_still_validates(tmp_path) -> None:
    from plumbline.cli import _validate  # noqa: PLC0415 - needs the jsonschema dev dependency

    assert _validate(_record(tmp_path, BLOCKED + AGAIN), None) == 0
