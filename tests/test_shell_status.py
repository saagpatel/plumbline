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
    raw = _record(tmp_path, command, {"exitCode": 0}, name=name)
    trace = Trace.from_dict(raw)
    assert trace.steps_of_kind("tool_call")[0].status is None
    assert "-> unknown" in build_prompt(trace)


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


@pytest.mark.parametrize("command", ["pytest -q", "go test ./...", "rg coproc README.md"])
def test_direct_calls_keep_their_success(tmp_path, command):
    step = _record(tmp_path, command, {"exitCode": 0})["steps"][1]
    assert step["status"] == "ok"
    assert step["ended_at"]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pytest tests/eval/test_api.py", "ok"),
        ("echo eval", "ok"),
        ("eval false", None),
        ("  eval 'pytest'", None),
        ("builtin eval false", None),
        ("command eval false", None),
    ],
)
def test_eval_as_command_or_path(tmp_path, command, expected):
    assert _record(tmp_path, command, {"exitCode": 0})["steps"][1]["status"] == expected
