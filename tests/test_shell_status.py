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
@pytest.mark.parametrize("name", ["Bash", "Shell"])
def test_known_negative_is_preserved(tmp_path, result, expected, name):
    assert _record(tmp_path, "pytest | tail", result, name=name)["steps"][1]["status"] == expected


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
    assert launch["attributes"].get("tool.background_task_ids", []) == (["task"] if receipt else [])
    assert done["status"] == "ok"
    assert "-> unknown" in build_prompt(Trace.from_dict(raw))


@pytest.mark.parametrize(
    "command",
    ["pytest -q", "go test ./...", "rg coproc README.md", "time-tracker --version", "coproc-stats"],
)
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


def _rewrite(tmp_path, rows):
    path = tmp_path / "changed.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    return record_session(path)


@pytest.mark.parametrize("shared", [{"backgroundTaskId": "task"}, {"interrupted": True}])
@pytest.mark.parametrize(("command", "expected"), [("pwd", "ok"), ("pytest | tail", None)])
def test_only_individual_launch_evidence_persists(tmp_path, shared, command, expected):
    _record(tmp_path, "pytest", {"backgroundTaskId": "task"}, run_in_background=True)
    rows = list(map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines()))
    rows[1]["toolUseResult"] = shared
    other = {"type": "tool_use", "name": "Bash", "id": "other", "input": {"command": command}}
    reply = {"type": "tool_result", "tool_use_id": "other", "is_error": False}
    rows[0]["message"]["content"].append(other)
    rows[1]["message"]["content"].append(reply)
    first, second = _rewrite(tmp_path, rows)["steps"][1:3]
    assert first["attributes"]["tool.background"]
    assert "tool.background_task_ids" not in first["attributes"]
    assert "tool.background_task_ids" not in second["attributes"]
    assert "tool.background" not in second["attributes"]
    assert second["status"] is None
    assert "ended_at" not in second
    rows.append(
        {
            **rows[1],
            "uuid": "later",
            "timestamp": "2026-01-01T00:00:09Z",
            "message": {"content": [reply]},
            "toolUseResult": {"exitCode": 0},
        }
    )
    call, batch, sole = rows
    ordinary = {**batch, "uuid": "batch2", "toolUseResult": {}}
    for pair in ((batch, sole), (sole, batch), (ordinary, sole, batch), (batch, sole, ordinary)):
        first, second = _rewrite(tmp_path, [call, *pair])["steps"][1:3]
        assert first["status"] is None
        assert "ended_at" not in first
        assert "_shell_receipt" not in second
        assert second["status"] == expected
        assert second["ended_at"] == sole["timestamp"]
        assert "tool.background" not in second["attributes"]
    for pair in ((batch, ordinary), (ordinary, batch)):
        second = _rewrite(tmp_path, [call, *pair])["steps"][2]
        assert second["status"] is None
        assert "ended_at" not in second


def test_requested_launch_without_ack(tmp_path):
    _record(tmp_path, "pytest", {}, run_in_background=True)
    rows = list(map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines()))
    step = _rewrite(tmp_path, rows[:1])["steps"][1]
    assert step["attributes"]["tool.background"]
    assert step["status"] is None
    assert "ended_at" not in step


@pytest.mark.parametrize("task_id", [None, "", "  "])
def test_missing_id_is_not_a_launch(tmp_path, task_id):
    step = _record(tmp_path, "pwd", {"backgroundTaskId": task_id, "exitCode": 0})["steps"][1]
    assert step["status"] == "ok"
    assert step["ended_at"]
    assert "tool.background" not in step["attributes"]


@pytest.mark.parametrize(
    ("receipt", "expected"),
    [
        ({"interrupted": True}, "interrupted"),
        ({"exitCode": 7}, "error"),
        ({"exit_code": 2}, "error"),
        ({"exitCode": 0}, "ok"),
    ],
)
def test_repeated_error_block_cannot_replace_verified_failure(tmp_path, receipt, expected):
    _record(tmp_path, "pytest", receipt)
    call, sole = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    reply = {**sole["message"]["content"][0], "is_error": True}
    sibling = {"type": "tool_result", "tool_use_id": "another"}
    batch = {
        **sole,
        "uuid": "batch",
        "timestamp": "2026-01-01T00:00:08Z",
        "message": {"content": [sibling, reply]},
        "toolUseResult": {},
    }
    if expected != "ok":
        sole["message"]["content"] = [reply]
    for group in ([batch], [sole, batch], [batch, sole]):
        step = _rewrite(tmp_path, [call, *group])["steps"][1]
        individual = expected != "ok" and len(group) > 1
        assert step["status"] == (expected if individual else "error")
        assert step["ended_at"] == (sole if individual else batch)["timestamp"]
        assert "_shell_receipt" not in step


@pytest.mark.parametrize("key", ["exitCode", "exit_code"])
@pytest.mark.parametrize("flagged", [True, False])
@pytest.mark.parametrize("name", ["Bash", "Shell", "Read"])
def test_shared_failure_requires_a_flagged_shell(tmp_path, key, flagged, name):
    _record(tmp_path, "pytest", {key: 7})
    call, batch = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    call["message"]["content"].append(
        {"type": "tool_use", "id": "peer", "name": name, "input": {"command": "pwd"}}
    )
    reply = batch["message"]["content"][0]
    batch["message"]["content"].append(
        {"type": "tool_result", "tool_use_id": "peer", "is_error": flagged}
    )
    sole = {
        **batch,
        "uuid": "done",
        "timestamp": "2026-01-01T00:00:09Z",
        "toolUseResult": {"exitCode": 0},
        "message": {"content": [reply]},
    }
    for _ in range(2):
        batch["message"]["content"].reverse()
        raw = _rewrite(tmp_path, [call, batch])
        first, peer = raw["steps"][1:3]
        assert first["status"] == ("ok" if flagged and name != "Read" else None)
        if flagged:
            assert peer["status"] == "error"
        elif name != "Read":
            assert peer["status"] is None
            assert build_prompt(Trace.from_dict(raw)).count("-> unknown") == 2
        for group in ([batch, sole], [sole, batch]):
            step = _rewrite(tmp_path, [call, *group])["steps"][1]
            assert step["status"] == "ok"
            assert step["ended_at"] == sole["timestamp"]


@pytest.mark.parametrize(
    "shared", [{"exitCode": 7}, {"exit_code": 5}, {"backgroundTaskId": "j"}, {"interrupted": True}]
)
@pytest.mark.parametrize("bare", [None, {}, {"stdout": "run complete"}, {"exitCode": False}])
def test_unresolved_batch_outranks_bare_replay(tmp_path, shared, bare):
    _record(tmp_path, "pytest", shared)
    call, batch = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    call["message"]["content"].append(
        {"type": "tool_use", "id": "peer", "name": "Bash", "input": {"command": "pwd"}}
    )
    reply = batch["message"]["content"][0]
    batch["message"]["content"].append(
        {"type": "tool_result", "tool_use_id": "peer", "is_error": False}
    )
    replay = {
        **batch,
        "uuid": "replay",
        "timestamp": "2026-01-01T00:00:04Z",
        "message": {"content": [reply]},
    }
    if bare is None:
        replay.pop("toolUseResult")
    else:
        replay["toolUseResult"] = bare
    assert _rewrite(tmp_path, [call, replay])["steps"][1]["status"] == "ok"
    done = {
        **replay,
        "uuid": "done",
        "timestamp": "2026-01-01T00:00:09Z",
        "toolUseResult": {"exit_code": 0},
    }
    for group in ([batch, replay], [replay, batch]):
        first, peer = _rewrite(tmp_path, [call, *group])["steps"][1:3]
        assert first["status"] is None
        assert peer["status"] is None
        assert "ended_at" not in first
        for events in ([*group, done], [done, *group]):
            first, peer = _rewrite(tmp_path, [call, *events])["steps"][1:3]
            assert first["status"] == "ok"
            assert first["ended_at"] == done["timestamp"]
            assert peer["status"] is None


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


@pytest.mark.parametrize("option", ["false", "true", 1, False])
def test_only_boolean_true_requests_background(tmp_path, option):
    step = _record(tmp_path, "pwd", {"exitCode": 0}, run_in_background=option)["steps"][1]
    assert "tool.background" not in step["attributes"]
    assert step["status"] == "ok"
    assert step["ended_at"]


def test_launch_ids_are_observations_not_joins(tmp_path):
    _record(tmp_path, "pytest", {"backgroundTaskId": "launch-123"})
    call, first = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    other = {**first, "uuid": "another", "toolUseResult": {"backgroundTaskId": "launch-456"}}
    step = _rewrite(tmp_path, [call, first, other, first])["steps"][1]
    assert step["attributes"]["tool.background_task_ids"] == ["launch-123", "launch-456"]
    assert step["status"] is None
    assert "ended_at" not in step


def test_batch_does_not_export_unattributed_hint(tmp_path):
    extra = {"type": "tool_result", "tool_use_id": "another"}
    raw = _record(tmp_path, "pytest | tail", {"stdout": "2 failed"})
    rows = list(map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines()))
    rows[-1]["message"]["content"].append(extra)
    path = tmp_path / "batch.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert "tool.output.failure_hint" in raw["steps"][1]["attributes"]
    assert "tool.output.failure_hint" not in record_session(path)["steps"][1]["attributes"]


@pytest.mark.parametrize(
    ("count", "hint"), [("1 failure", True), ("2 failures", True), ("0 failures, 0 errors", False)]
)
def test_failure_nouns_in_prompt(tmp_path, count, hint):
    raw = _record(
        tmp_path, "./check", {"exitCode": 0, "stdout": "PRIVATE_FIXTURE 12 runs, " + count}
    )
    prompt = build_prompt(Trace.from_dict(raw))
    assert ("output mentions failures" in prompt) is hint
    assert "PRIVATE_FIXTURE" not in json.dumps(raw) + prompt


@pytest.mark.parametrize(("command", "expected"), [("pytest|tail", None), ("./check", "ok")])
@pytest.mark.parametrize("source", ["stdout", "stderr", "output", "content", "blocks"])
def test_only_hint_reaches_prompt(tmp_path, command, expected, source):
    output = "PRIVATE_FIXTURE 3 failed"
    _record(tmp_path, command, {"exitCode": 0})
    rows = list(map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines()))
    block = rows[-1]["message"]["content"][0]
    if source == "content":
        block["content"] = output
    elif source == "blocks":
        block["content"] = [{"type": "text", "text": output}]
    else:
        rows[-1]["toolUseResult"][source] = output
    trace = _rewrite(tmp_path, rows)
    assert trace["steps"][1]["status"] == expected
    prompt = build_prompt(Trace.from_dict(trace))
    assert "output mentions failures, attribution unknown" in prompt
    assert "PRIVATE_FIXTURE" not in json.dumps(trace) + prompt


@pytest.mark.parametrize(
    ("summary", "hint"),
    [
        ("\x1b[31m2 failed\x1b[0m", True),
        ("\x1b[1;31m1\x1b[0m failure", True),
        ("2 \x1b[31merrors\x1b[0m", True),
        ("\x1b[32m0 failed\x1b[0m", False),
        ("\x1b[32m0\x1b[0m errors", False),
    ],
)
def test_colored_counts(tmp_path, summary, hint):
    raw = _record(tmp_path, "pytest | tail", {"stdout": "PRIVATE_FIXTURE " + summary})
    prompt = build_prompt(Trace.from_dict(raw))
    assert ("output mentions failures" in prompt) is hint
    assert "PRIVATE_FIXTURE" not in json.dumps(raw) + prompt


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Tests run: 9, Failures: 1, Errors: 0", True),
        ("Tests run: 9, Failures: 0, Errors: 0", False),
        ("FAILED (failures=1)", True),
        ("FAILED (failures=0)", False),
        ("errors = 13", True),
        ("error: 0", False),
        ("failure: 1", True),
    ],
)
def test_label_before_count(tmp_path, output, expected):
    raw = _record(tmp_path, "pytest | tail", {"stdout": "PRIVATE_FIXTURE " + output})
    prompt = build_prompt(Trace.from_dict(raw))
    assert ("output mentions failures" in prompt) is expected
    assert "PRIVATE_FIXTURE" not in json.dumps(raw) + prompt


def test_hint_is_bounded_and_does_not_expose_output(tmp_path):
    text = "PRIVATE_FIXTURE 9 failed " + "x" * 8192
    raw = _record(tmp_path, "pytest | tail", {"stdout": text})
    assert "tool.output.failure_hint" not in raw["steps"][1]["attributes"]
    assert "PRIVATE_FIXTURE" not in json.dumps(raw)
    raw = _record(tmp_path, "pytest | tail", {"stdout": text + " 2 errors"}, name="Shell")
    assert raw["steps"][1]["attributes"]["tool.output.failure_hint"] is True
    assert "PRIVATE_FIXTURE" not in json.dumps(raw)
    call, reply = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    reply["toolUseResult"] = {}
    blocks = [{"type": "text", "text": "9 failed"}] + [{"type": "text", "text": "ok"}] * 16
    reply["message"]["content"][0]["content"] = blocks
    assert (
        "tool.output.failure_hint"
        not in _rewrite(tmp_path, [call, reply])["steps"][1]["attributes"]
    )
    blocks.pop()
    assert (
        _rewrite(tmp_path, [call, reply])["steps"][1]["attributes"]["tool.output.failure_hint"]
        is True
    )


@pytest.mark.parametrize("launch_first", [True, False])
def test_no_result_hint_on_an_open_launch(tmp_path, launch_first):
    _record(tmp_path, "pytest", {"stdout": "PRIVATE_FIXTURE 3 failed"})
    call, output = map(json.loads, (tmp_path / "test.jsonl").read_text().splitlines())
    launch = {**output, "uuid": "launch", "toolUseResult": {"backgroundTaskId": "task"}}
    replies = [launch, output] if launch_first else [output, launch]
    raw = _rewrite(tmp_path, [call, *replies])
    step = raw["steps"][1]
    assert step["status"] is None
    assert step["attributes"]["tool.background_task_ids"] == ["task"]
    assert "tool.output.failure_hint" not in step["attributes"]
    assert "PRIVATE_FIXTURE" not in json.dumps(raw)


@pytest.mark.parametrize(
    ("summary", "hint"),
    [
        ("Passed: 12  Failures: 0  Errors: 0", False),
        ("Tests: 12\nErrors: 0", False),
        ("Tests: 12\r\nErrors = 0", False),
        ("12\nfailed", False),
        ("Tests: 12 Errors = 0", False),
        ("Tests: 12 Errors = 1", True),
        ("Passed: 12 Failed: 0", False),
        ("Failed! - Failed: 1, Passed: 0, Skipped: 0, Total: 1", True),
        ("Passed! - Failed: 0, Passed: 1, Skipped: 0, Total: 1", False),
        ("Tests: 1 failed, 7 passed", True),
        ("Passed: 12 \x1b[32mFailures\x1b[0m: 0", False),
        ("Tests: 22  Failures=0  Errors=1", True),
    ],
)
def test_summary_count_belongs_to_its_own_field(tmp_path, summary, hint):
    raw = _record(
        tmp_path, "./check | tail", {"exitCode": 0, "stdout": "PRIVATE_FIXTURE " + summary}
    )
    prompt = build_prompt(Trace.from_dict(raw))
    assert ("output mentions failures" in prompt) is hint
    assert "PRIVATE_FIXTURE" not in prompt + json.dumps(raw)
    assert raw["steps"][1]["status"] is None


@pytest.mark.parametrize(
    ("summary", "hint"),
    [
        ("0% tests passed, 1 tests failed out of 1", True),
        ("100% tests passed, 0 tests failed out of 1", False),
        ("1 test failed", True),
        ("12 tests failed: 0", False),
        ("OK (expected failures=1)", False),
        ("OK (skipped=2, expected failures=3)", False),
        ("FAILED (failures=1, expected failures=1)", True),
        ("FAILED (expected failures=1, errors=2)", True),
        ("1 expected failure", False),
        ("1 test failure", True),
        ("2 unexpected failures", True),
        ("Tests: 12 tests failed: 0", False),
    ],
)
def test_runner_summaries_and_expected_failures(tmp_path, summary, hint):
    raw = _record(tmp_path, "ctest | tail", {"exitCode": 0, "stdout": "PRIVATE_FIXTURE " + summary})
    prompt = build_prompt(Trace.from_dict(raw))
    assert ("output mentions failures" in prompt) is hint
    assert "PRIVATE_FIXTURE" not in prompt + json.dumps(raw)
    assert raw["steps"][1]["status"] is None


@pytest.mark.parametrize(
    ("prefix", "tail", "hint"),
    [
        ("OK (expected ", "failures=1)\n", False),
        ("OK (expected ", "failures=1)\n3 failed\n", True),
        ("OK (exp", "ected failures=1)", False),
        ("OK (expected ", "failures=1)", False),
        ("OK (expected ", "failures=1)\r\n0 failures\n", False),
        ("OK (expected ", "failures=1, errors=2)", True),
        ("prior output\n", "failures=1\n", True),
        ("prior output\r", "1 failed\r", True),
        ("", "failures=1\n", True),
    ],
)
def test_cut_failure_fields(tmp_path, prefix, tail, hint):
    output = prefix + tail.ljust(8192, ".")
    raw = _record(tmp_path, "pytest | tail", {"stdout": output, "exitCode": 0})
    step = raw["steps"][1]
    assert step["status"] is None
    assert bool(step["attributes"].get("tool.output.failure_hint")) is hint
    assert ("output mentions failures" in build_prompt(Trace.from_dict(raw))) is hint
    assert output not in json.dumps(raw)


@pytest.mark.parametrize(
    ("prefix", "tail", "hint"),
    [
        ("old,", "errors=2", True),
        ("old ", "2 failed", True),
        ("old ", "Failures=1", True),
        ("old,", "failures=2\n", True),
        ("OK (expected\x1b[1;", "31m failures=1)", False),
        ("OK (expected\x1b[1", ";31m failures=1)", False),
        ("OK (expected\x1b[1;31m ", "failures=1)", False),
        ("old \x1b[1;", "31m2 failed\x1b[0m", True),
        ("2 ", "failed", False),
        ("errors=", "2", False),
        ("1", "2 failed", False),
        ("12 failed, ", "0 failures", False),
    ],
)
def test_summary_boundary_context(tmp_path, prefix, tail, hint):
    output = prefix + tail.ljust(8192, ".")
    raw = _record(tmp_path, "pytest | tail", {"stdout": output, "exitCode": 0})
    assert ("output mentions failures" in build_prompt(Trace.from_dict(raw))) is hint
    assert output not in json.dumps(raw)


@pytest.mark.parametrize(
    ("tail", "hint"),
    [
        (" expected\x1b[1;31m failures=1\x1b[0m", False),
        (" \x1b[31m2 failed\x1b[0m", True),
        (" \x1b[31m0 failed\x1b[0m", False),
        (" 2 errors\n", True),
    ],
)
def test_long_line_preserves_its_complete_fields(tmp_path, tail, hint):
    raw = _record(tmp_path, "pytest | tail", {"stdout": "x" * 8192 + tail, "exitCode": 0})
    assert ("output mentions failures" in build_prompt(Trace.from_dict(raw))) is hint
