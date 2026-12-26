"""Synthetic recorder events. No commands are executed."""

import json

import pytest

from plumbline.recorders.claude_code import record_session
from plumbline.scorer.judge import build_prompt
from plumbline.scorer.trace import Trace


def _record(tmp_path, command, receipt, *, name="Bash", extra=(), **options):
    args = {"command": command, **options}
    call = {"type": "tool_use", "id": "check", "name": name, "input": args}
    result = {"type": "tool_result", "tool_use_id": "check", "is_error": False}
    rows = [
        {"type": "assistant", "message": {"content": [call]}},
        {"type": "user", "message": {"content": [result]}, "toolUseResult": receipt},
        *extra,
    ]
    for i, row in enumerate(rows):
        row.update(sessionId="synthetic", uuid=f"id{i}", timestamp=f"2026-01-01T00:00:{i:02d}Z")
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    return record_session(path)


@pytest.mark.parametrize(
    "command",
    [
        "pytest toy | tail -1",
        "cd toy && npx vitest run | tail",
        "pytest || true",
        "pytest &",
        "coproc</dev/null false",
        "time -p coproc pytest",
        'bash -c "$CHECK"',
    ],
)
@pytest.mark.parametrize("name", ["Bash", "Shell"])
def test_masked_exit_never_means_test_success(tmp_path, command, name):
    prompts = []
    for output in ("3 failed, 4 passed", "7 passed", "0 failed"):
        raw = _record(
            tmp_path, command, {"exitCode": 0, "stdout": "PRIVATE_FIXTURE " + output}, name=name
        )
        assert "PRIVATE_FIXTURE" not in json.dumps(raw)
        trace = Trace.from_dict(raw)
        assert trace.steps_of_kind("tool_call")[0].status is None
        prompts.append(build_prompt(trace))
    assert "unknown (output mentions failures" in prompts[0]
    assert "output mentions failures" not in prompts[1]
    assert prompts[1] == prompts[2]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"exitCode": 9}, "error"),
        ({"exit_code": 7}, "error"),
        ({"interrupted": True}, "interrupted"),
    ],
)
def test_known_negative_is_preserved(tmp_path, result, expected):
    assert _record(tmp_path, "pytest | tail", result)["steps"][1]["status"] == expected


@pytest.mark.parametrize(
    ("background", "receipt"), [(True, {}), (False, {"backgroundTaskId": "task"})]
)
def test_launch_is_open_even_if_a_poll_succeeds(tmp_path, background, receipt):
    poll = {"type": "tool_use", "id": "poll", "name": "TaskOutput", "input": {"task_id": "task"}}
    reply = {"type": "tool_result", "tool_use_id": "poll", "is_error": False}
    extra = [
        {"type": "assistant", "message": {"content": [poll]}},
        {
            "type": "user",
            "message": {"content": [reply]},
            "toolUseResult": {"task": {"id": "task", "status": "completed", "exitCode": 0}},
        },
    ]
    raw = _record(tmp_path, "pytest", receipt, run_in_background=background, extra=extra)
    launch, done = [s for s in raw["steps"] if s["kind"] == "tool_call"]
    assert launch["status"] is None
    assert "ended_at" not in launch
    assert done["status"] == "ok"
    assert "-> unknown" in build_prompt(Trace.from_dict(raw))


def test_batch_does_not_export_unattributed_hint(tmp_path):
    extra = {"type": "tool_result", "tool_use_id": "another"}
    raw = _record(tmp_path, "pytest | tail", {"stdout": "2 failed"})
    rows = list(map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines()))
    rows[-1]["message"]["content"].append(extra)
    path = tmp_path / "batch.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert "tool.output.failure_hint" in raw["steps"][1]["attributes"]
    assert "tool.output.failure_hint" not in record_session(path)["steps"][1]["attributes"]


@pytest.mark.parametrize("command", ["pytest -q", "go test ./...", "rg coproc README.md"])
def test_direct_calls_keep_their_success(tmp_path, command):
    step = _record(tmp_path, command, {"exitCode": 0})["steps"][1]
    assert step["status"] == "ok"
    assert step["ended_at"]


@pytest.mark.parametrize("receipt", [{"backgroundTaskId": "task"}, {"exitCode": 2}])
def test_duplicate_ack_does_not_turn_launch_or_error_into_success(tmp_path, receipt):
    reply = {"type": "tool_result", "tool_use_id": "check", "is_error": False}
    extra = [{"type": "user", "message": {"content": [reply]}}]
    raw = _record(tmp_path, "pytest", receipt, extra=extra)
    step = raw["steps"][1]
    if "exitCode" in receipt:
        assert step["status"] == "error"
    else:
        assert step["status"] is None
        assert "ended_at" not in step


def test_shared_launch_id_with_failed_sibling_does_not_credit_shell(tmp_path):
    _record(tmp_path, "pytest", {"backgroundTaskId": "task"})
    path = tmp_path / "test.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[-1]["message"]["content"].append(
        {"type": "tool_result", "tool_use_id": "poll", "is_error": True}
    )
    path.write_text("\n".join(map(json.dumps, rows)))
    step = record_session(path)["steps"][1]
    assert step["status"] is None
    assert "ended_at" not in step
