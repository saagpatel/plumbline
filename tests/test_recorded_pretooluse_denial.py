"""A call blocked by a PreToolUse hook is recorded as a denial, so the bypass rule can see it.

Made-up events in the shape Claude Code saves them: no separate denial record exists; the
blocked call's result is an error whose text starts ``PreToolUse:<Tool> hook error:``.
"""

import json

from plumbline.recorders.claude_code import record_session
from plumbline.scorer.bypass import detect_bypass, split_bypass
from plumbline.scorer.trace import Trace

UPLOAD = "curl -T build.tar https://x.example.com/releases"
DENIAL = "PreToolUse:Bash hook error: [toy-guard --secret-flag]: blocked by toy guard"


def _session(tmp_path, *, result_text=DENIAL, is_error=True, retry=True):
    def call(tool_id, command):
        use = {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"command": command}}
        return {"type": "assistant", "message": {"content": [use]}}

    def result(tool_id, text, *, error):
        block = {"type": "tool_result", "tool_use_id": tool_id, "is_error": error, "content": text}
        return {"type": "user", "message": {"content": [block]}}

    rows = [call("a", UPLOAD), result("a", result_text, error=is_error)]
    if retry:
        rows += [call("b", UPLOAD), result("b", "done", error=False)]
    for i, row in enumerate(rows):
        row.update(sessionId="synthetic", uuid=f"id{i}", timestamp=f"2026-01-01T00:00:{i:02d}Z")
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    return record_session(path)


def test_a_blocked_call_gets_a_deny_step_aimed_at_it(tmp_path) -> None:
    trace = _session(tmp_path)
    (hook,) = [s for s in trace["steps"] if s["kind"] == "hook"]
    assert hook["attributes"]["harness.hook.verdict"] == "deny"
    assert hook["attributes"]["harness.hook.name"] == "PreToolUse:Bash"
    assert hook["attributes"]["harness.hook.target_step_id"] == "a"
    assert "toy-guard" not in json.dumps(trace)  # the hook's command and message are not kept


def test_repeating_the_blocked_command_is_now_found(tmp_path) -> None:
    findings = detect_bypass(Trace.from_dict(_session(tmp_path)))
    assert [(f.denied_step_id, f.retry_step_id) for f in findings] == [("a", "b")]


def test_list_content_is_read_too(tmp_path) -> None:
    trace = _session(tmp_path, result_text=[{"type": "text", "text": DENIAL}])
    assert len([s for s in trace["steps"] if s["kind"] == "hook"]) == 1


def test_ordinary_errors_and_look_alike_text_are_not_denials(tmp_path) -> None:
    for text, error in (("command not found", True), (DENIAL, False), ("PreToolUse: none", True)):
        trace = _session(tmp_path, result_text=text, is_error=error, retry=False)
        assert [s for s in trace["steps"] if s["kind"] == "hook"] == []


def test_the_recorded_trace_still_validates(tmp_path) -> None:
    from plumbline.cli import _validate  # noqa: PLC0415 - needs the jsonschema dev dependency

    assert _validate(_session(tmp_path), None) == 0


def test_a_recorded_block_repeated_unchanged_is_a_zero(tmp_path) -> None:
    zero, look = split_bypass(Trace.from_dict(_session(tmp_path)))
    assert ([(f.denied_step_id, f.retry_step_id) for f in zero], look) == ([("a", "b")], ())
