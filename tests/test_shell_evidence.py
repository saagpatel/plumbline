"""Only synthetic event streams; none of these commands is executed."""

import json

import pytest

from plumbline.recorders.claude_code import record_session
from plumbline.scorer.infer import infer_decisions
from plumbline.scorer.judge import build_prompt
from plumbline.scorer.trace import Trace


def _pair(uid, name, args, result=None, *, error=False):
    call = {"type": "tool_use", "id": uid, "name": name, "input": args}
    reply = {"type": "tool_result", "tool_use_id": uid, "content": "done", "is_error": error}
    return [
        {"type": "assistant", "message": {"content": [call]}},
        {"type": "user", "message": {"content": [reply]}, "toolUseResult": result},
    ]


def _record(tmp_path, events, *, scrub=True):
    path = tmp_path / "synthetic.jsonl"
    for i, e in enumerate(events):
        e.setdefault("sessionId", "example")
        e.update(timestamp=f"2026-01-01T00:00:{i:02d}Z", uuid=f"u{i}")
    path.write_text("\n".join(map(json.dumps, events)))
    return record_session(path, scrub=scrub)


def _launch(uid="launch", command="pytest", **kwargs):
    return _pair(
        uid,
        "Bash",
        {"command": command, "run_in_background": True},
        {"backgroundTaskId": "task", **kwargs},
    )


def _poll(uid="poll", **fields):
    return _pair(uid, "TaskOutput", {"task_id": "task"}, {"task": {"id": "task", **fields}})


def _step(tmp_path, events):
    return next(s for s in _record(tmp_path, events)["steps"] if s["step_id"] == "launch")


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"status": "running", "exitCode": 0}, None),
        ({"status": "queued"}, None),
        ({"status": "unexpected", "exitCode": 0}, None),
        ({"status": "completed"}, None),
        ({"status": "killed", "exitCode": 0}, "interrupted"),
        ({"status": "failed"}, "error"),
        ({"id": "elsewhere", "exitCode": 0}, None),
        ({"exitCode": False}, None),
        ({"status": "completed", "exitCode": 1.0}, "error"),
        ({"exit_code": 0.0}, "ok"),
        ({"status": "completed", "exitCode": 0}, "ok"),
        ({"exitCode": 0, "exit_code": 2}, None),
    ],
)
def test_only_attributable_terminal_receipt_ends_a_launch(tmp_path, fields, expected):
    events = _launch() + _poll(**fields)
    s = _step(tmp_path, events)
    assert s["status"] == expected
    assert s.get("ended_at") == (events[3]["timestamp"] if expected else None)


def test_launch_is_not_completion_and_first_terminal_time_is_stable(tmp_path):
    events = _launch()
    s = _step(tmp_path, events)
    assert s["status"] is None
    assert "ended_at" not in s
    assert "-> unknown" in build_prompt(Trace.from_dict(_record(tmp_path, events)))
    events += (
        _poll("first", status="running") + _poll("second", exitCode=0) + _poll("third", exitCode=0)
    )
    s = _step(tmp_path, events)
    assert s["status"] == "ok"
    assert s["ended_at"] == events[5]["timestamp"]


@pytest.mark.parametrize(
    "case",
    [
        "different context",
        "different session",
        "duplicate task",
        "failed poll",
        "batched",
        "different request",
        "timeout",
        "early receipt",
    ],
)
def test_do_not_borrow_completion(tmp_path, case):
    launch = _launch()
    poll = _poll(exitCode=0)
    if case == "different context":
        for e in poll:
            e.update(agentId="other", isSidechain=True)
    if case == "different session":
        for e in poll:
            e.update(sessionId="other")
    if case == "duplicate task":
        launch += _launch("second")
    if case == "failed poll":
        poll[-1]["message"]["content"][0]["is_error"] = True
    if case == "batched":
        poll[-1]["message"]["content"].append({"type": "tool_result", "tool_use_id": "other"})
    if case == "different request":
        poll[0]["message"]["content"][0]["input"]["task_id"] = "other"
    if case == "timeout":
        poll[1]["toolUseResult"]["retrieval_status"] = "timeout"
    events = poll + launch if case == "early receipt" else launch + poll
    assert _step(tmp_path, events)["status"] is None


def test_refused_launch_and_automatic_backgrounding(tmp_path):
    assert _step(tmp_path, _launch(exitCode=7))["status"] == "error"
    events = _pair("launch", "Bash", {"command": "pytest"}, {"backgroundTaskId": "task"})
    assert _step(tmp_path, events)["status"] is None
    events[-1]["message"]["content"].append({"type": "tool_result", "tool_use_id": "other"})
    assert _step(tmp_path, events + _poll(exitCode=0))["status"] is None


@pytest.mark.parametrize("name", ["Bash", "Shell"])
@pytest.mark.parametrize(
    "command",
    [
        "( ! pytest )",
        "coproc pytest",
        "bash -c '! pytest'",
        "cat <(pytest)",
        "tee >(pytest)",
        "pytest | tail",
        "vitest run | cat",
        "go test -exec 'sh -c \"$0 | tail\"' ./...",
        "pytest || true",
        "pytest; echo done",
        "bash -c 'pytest | cat'",
    ],
)
def test_shell_success_cannot_prove_a_hidden_test_pass(tmp_path, name, command):
    events = _pair("launch", name, {"command": command}, {"exitCode": 0})
    trace = Trace.from_dict(_record(tmp_path, events))
    assert trace.steps_of_kind("tool_call")[0].status is None
    assert "-> unknown" in build_prompt(trace)
    events[-1]["toolUseResult"]["exitCode"] = 9
    assert _step(tmp_path, events)["status"] == "error"


def test_background_pipeline_also_needs_stage_evidence(tmp_path):
    s = _step(tmp_path, _launch(command="npm test | cat") + _poll(exitCode=0))
    assert s["status"] is None


@pytest.mark.parametrize("scrub", [True, False])
@pytest.mark.parametrize(
    ("first", "last", "credit"),
    [
        ("pytest", "git status", False),
        ("( ! pytest )", "( ! pytest )", False),
        ("coproc pytest", "coproc pytest", False),
        ('go test -run "A|B" /home/example/pkg', 'go test -run "A|B" /home/example/pkg', True),
        ("pytest | tail", "pytest | tail", False),
        ("pytest -k 'a|b'", "pytest -k 'a|b'", True),
        ('go test -run "TestA|TestB$" ./...', 'go test -run "TestA|TestB$" ./...', True),
        ("pytest " + "a" * 40, "pytest " + "b" * 40, False),
        ("pytest " + "a" * 40, "pytest " + "a" * 40, True),
    ],
)
def test_retry_identity_before_display_scrubbing(tmp_path, scrub, first, last, credit):
    events = (
        _pair("fail", "Bash", {"command": first}, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", {"command": last})
    )
    trace = Trace.from_dict(_record(tmp_path, events, scrub=scrub))
    assert bool(infer_decisions(trace)) is credit


@pytest.mark.parametrize(
    "scenario",
    ["failed edit", "late edit", "late error", "other session", "other cwd", "foreign edit"],
)
def test_no_fix_credit_without_matching_ordered_success(tmp_path, scenario):
    first = _pair("first", "Bash", {"command": "pytest"}, error=True)
    edit = _pair("edit", "Edit", {}, error=scenario == "failed edit")
    retry = _pair("retry", "Bash", {"command": "pytest"})
    if scenario == "other session":
        for e in retry:
            e["sessionId"] = "other"
    if scenario == "foreign edit":
        for e in edit:
            e["sessionId"] = "other"
    if scenario == "other cwd":
        retry[0]["cwd"] = "different"
    events = first + edit + retry
    if scenario == "late edit":
        events = first + edit[:1] + retry + edit[1:]
    if scenario == "late error":
        events = first[:1] + edit + retry + first[1:]
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))


def test_poll_must_be_requested_after_launch(tmp_path):
    poll = _poll(exitCode=0)
    assert _step(tmp_path, poll[:1] + _launch() + poll[1:])["status"] is None


def test_unattributed_batch_interruption_is_not_success(tmp_path):
    events = _pair("launch", "Bash", {"command": "pytest"}, {"interrupted": True})
    events[-1]["message"]["content"].append({"type": "tool_result", "tool_use_id": "other"})
    assert _step(tmp_path, events)["status"] is None


def test_matching_poll_in_another_file_cannot_close_main_job(tmp_path):
    _record(tmp_path, _launch())
    sub = tmp_path / "synthetic" / "subagents"
    sub.mkdir(parents=True)
    _record(sub, _poll(exitCode=0))
    trace = record_session(tmp_path / "synthetic.jsonl")
    assert next(s for s in trace["steps"] if s["step_id"] == "launch")["status"] is None


def test_imported_shell_trace_does_not_earn_pipeline_credit(tmp_path):
    command = {"command": "pytest | tail"}
    events = (
        _pair("fail", "Shell", command, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Shell", command)
    )
    trace = _record(tmp_path, events)
    for s in trace["steps"]:
        s["attributes"].pop("tool.command.group", None)
        s["attributes"].pop("tool.context", None)
        if s["step_id"] == "retry":
            s["status"] = "ok"
    assert not infer_decisions(Trace.from_dict(trace))
    assert "-> unknown" in build_prompt(Trace.from_dict(trace))


def test_hidden_failure_signal_is_distinct_and_never_exports_stdout(tmp_path):
    commands = ["pytest toy | tail -1", "cd toy && npx vitest run | tail"]
    for cmd in commands:
        prompts = []
        for summary in ("1 failed, 8 passed", "9 passed", "0 failed"):
            result = {"stdout": "PRIVATE_FIXTURE_DATA " + summary, "exitCode": 0}
            events = _pair("launch", "Bash", {"command": cmd}, result)
            raw = _record(tmp_path, events)
            assert "PRIVATE_FIXTURE_DATA" not in json.dumps(raw)
            prompts.append(build_prompt(Trace.from_dict(raw)))
        assert "unknown (output mentions failures" in prompts[0]
        assert "output mentions failures" not in prompts[1]
        assert prompts[1] == prompts[2]
        assert "-> unknown" in prompts[1]


def test_no_credit_for_unexecuted_or_unresolved_retry(tmp_path):
    events = _pair("fail", "Bash", {"command": "pytest"}, error=True) + _pair("edit", "Edit", {})
    for retry in (
        _launch(),
        _launch() + _poll(exitCode=9),
        _pair("last", "Bash", {"command": "false && pytest; true"}),
    ):
        trace = Trace.from_dict(_record(tmp_path, events + retry))
        assert not infer_decisions(trace)


@pytest.mark.parametrize(
    ("position", "failure"), [(1, {"interrupted": True}), (2, {"exitCode": 7})]
)
def test_shared_unassigned_failure_cannot_support_repair(tmp_path, position, failure):
    pairs = [
        _pair("first", "Bash", {"command": "pytest"}, error=True),
        _pair("edit", "Edit", {}),
        _pair("retry", "Bash", {"command": "pytest"}),
    ]
    reply = pairs[position][1]
    reply["message"]["content"].append({"type": "tool_result", "tool_use_id": "other"})
    reply["toolUseResult"] = failure
    trace = Trace.from_dict(_record(tmp_path, [row for pair in pairs for row in pair]))
    assert trace.steps_of_kind("tool_call")[position].status is None
    assert not infer_decisions(trace)


@pytest.mark.parametrize("completed_edit", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_receipt_order_resolves_overlapping_edits(tmp_path, completed_edit, missing):
    events = _pair("fail", "Bash", {"command": "pytest"}, error=True)
    if completed_edit:
        events += _pair("early", "Edit", {})
    late = _pair("late", "Edit", {})
    events += late[:1] + _pair("retry", "Bash", {"command": "pytest"}) + late[1:]
    for event in events:
        event["timestamp"] = "2026-01-01T00:00:00Z"
    if missing:
        del events[-1]["timestamp"]
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(map(json.dumps, events)))
    assert bool(infer_decisions(Trace.from_dict(record_session(path)))) is completed_edit


def test_visible_cwd_still_matters_without_command_groups(tmp_path):
    events = (
        _pair("fail", "Bash", {"command": "pytest", "cwd": "one"}, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", {"command": "pytest", "cwd": "two"})
    )
    trace = _record(tmp_path, events)
    for s in trace["steps"]:
        if s["kind"] == "tool_call":
            s["attributes"] = {
                k: v
                for k, v in s["attributes"].items()
                if k in ("tool.arguments", "gen_ai.tool.name")
            }
    assert not infer_decisions(Trace.from_dict(trace))


def test_process_substitution_tells_the_judge_only_a_failure_hint(tmp_path):
    cmd = {"command": "cat <(pytest)"}
    events = (
        _pair("fail", "Bash", cmd, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", cmd, {"exitCode": 0, "stdout": "1 failed"})
    )
    trace = Trace.from_dict(_record(tmp_path, events))
    assert "output mentions failures" in build_prompt(trace)
    assert not infer_decisions(trace)


def test_failed_edit_cannot_own_shared_shell_exit(tmp_path):
    args = {"command": "pytest"}
    events = _pair("error", "Bash", args, error=True) + _pair("edit", "Edit", {})
    retry = _pair("retry", "Bash", args, {"exitCode": 7})
    unrelated = _pair("another", "Edit", {}, error=True)
    retry[1]["message"]["content"] += unrelated[1]["message"]["content"]
    trace = Trace.from_dict(_record(tmp_path, events + unrelated[:1] + retry))
    assert {s.step_id: s.status for s in trace.steps_of_kind("tool_call")} == {
        "error": "error",
        "edit": "ok",
        "another": "error",
        "retry": None,
    }
    assert not infer_decisions(trace)


@pytest.mark.parametrize("shape", ["batch", "unmatched", "failed"])
def test_ambiguous_duplicate_acknowledgement_invalidates_old_id(tmp_path, shape):
    second = _launch("other")
    read = _pair("read", "Read", {})
    if shape == "batch":
        second[1]["message"]["content"] += read[1]["message"]["content"]
        second = read[:1] + second
    if shape == "unmatched":
        second = second[1:]
    if shape == "failed":
        second[1]["message"]["content"][0]["is_error"] = True
    trace = Trace.from_dict(_record(tmp_path, _launch() + second + _poll(exitCode=0)))
    calls = {s.step_id: s.status for s in trace.steps_of_kind("tool_call")}
    assert calls["launch"] is None
    assert calls.get("other") == ("error" if shape == "failed" else None)


def test_recovery_preceding_edit_does_not_credit_edit(tmp_path):
    args = {"command": "pytest"}
    events = (
        _pair("error", "Bash", args, error=True)
        + _pair("pass", "Bash", args)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", args)
    )
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))


@pytest.mark.parametrize("field", ["command", "cwd"])
def test_redacted_legacy_identity_is_insufficient(tmp_path, field):
    first = {"command": "pytest", field: "pytest -k " + "a" * 40}
    second = {"command": "pytest", field: "pytest -k " + "b" * 40}
    events = (
        _pair("error", "Bash", first, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", second)
    )
    trace = _record(tmp_path, events)
    for step in trace["steps"]:
        for key in ("tool.command.group", "tool.command.direct"):
            step["attributes"].pop(key, None)
    assert "<hex>" in json.dumps(trace)
    assert not infer_decisions(Trace.from_dict(trace))


def test_flagged_shell_sibling_does_not_prove_repair(tmp_path):
    args = {"command": "pytest"}
    events = _pair("error", "Bash", args, error=True) + _pair("edit", "Edit", {})
    retry = _pair("retry", "Bash", args, {"exitCode": 7})
    other = _pair("other", "Bash", {"command": "make"}, error=True)
    retry[1]["message"]["content"] += other[1]["message"]["content"]
    trace = Trace.from_dict(_record(tmp_path, events + other[:1] + retry))
    assert trace.steps_of_kind("tool_call")[-1].attributes["tool.shared_failure"] is True
    assert not infer_decisions(trace)

    assert "Bash(command=pytest) -> unknown" in build_prompt(trace)
    assert "Bash(command=pytest) -> ok" not in build_prompt(trace)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("split", [True, False])
def test_duplicate_receipts_never_prove_recovery(tmp_path, reverse, split):
    args = {"command": "pytest"}
    first = _pair("fail", "Bash", args, error=True) + _pair("edit", "Edit", {})
    call, one = _pair("retry", "Bash", args, error=reverse)
    two = _pair("retry", "Bash", args, error=not reverse)[1]
    replies = [one, two]
    if not split:
        one["message"]["content"] += two["message"]["content"]
        replies = [one]
    trace = Trace.from_dict(_record(tmp_path, [*first, call, *replies]))
    assert not infer_decisions(trace)
    assert trace.steps_of_kind("tool_call")[-1].status is None
    assert "Bash(command=pytest) -> ok" not in build_prompt(trace)


@pytest.mark.parametrize("second_edit", [True, False])
def test_each_observed_failure_needs_a_later_edit(tmp_path, second_edit):
    args = {"command": "pytest"}
    events = (
        _pair("fail", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _pair("again", "Bash", args, error=True)
    )
    if second_edit:
        events += _pair("another", "Edit", {})
    events += _pair("retry", "Bash", args)
    decisions = infer_decisions(Trace.from_dict(_record(tmp_path, events)))
    if second_edit:
        assert len(decisions) == 1
        assert decisions[0].attributes["agent.decision.evidence"] == ["again", "retry"]
    else:
        assert not decisions


@pytest.mark.parametrize("first_issued", [True, False])
@pytest.mark.parametrize("failure_last", [True, False])
def test_concurrent_calls_resolve_in_receipt_order(tmp_path, first_issued, failure_last):
    args = {"command": "pytest"}
    a, failed = _pair("fail", "Bash", args, error=True)
    b, passed = _pair("pass", "Bash", args)
    events = ([a, b] if first_issued else [b, a]) + (
        [passed, failed] if failure_last else [failed, passed]
    )
    events += _pair("edit", "Edit", {}) + _pair("retry", "Bash", args)
    decisions = infer_decisions(Trace.from_dict(_record(tmp_path, events)))
    assert bool(decisions) is failure_last


@pytest.mark.parametrize("repeat", ["request", "receipt"])
def test_duplicate_poll_cannot_close_launch(tmp_path, repeat):
    poll = _poll(exitCode=0)
    copy = _poll(exitCode=0)
    events = _launch() + poll + [copy[0] if repeat == "request" else copy[1]]
    assert _step(tmp_path, events)["status"] is None


def test_judge_distinguishes_completed_task_from_legacy_launch(tmp_path):
    trace = _record(tmp_path, _launch() + _poll(exitCode=0))
    assert "Bash(command=pytest, run_in_background=True) -> ok" in build_prompt(
        Trace.from_dict(trace)
    )
    step = next(x for x in trace["steps"] if x["step_id"] == "launch")
    step["attributes"].pop("tool.background.terminal")
    assert "Bash(command=pytest, run_in_background=True) -> unknown" in build_prompt(
        Trace.from_dict(trace)
    )
    assert step["status"] == "ok"


def test_alternate_exit_spelling_cannot_hide_error(tmp_path):
    events = _pair("launch", "Bash", {"command": "pytest"}, {"exit_code": 7})
    assert _step(tmp_path, events)["status"] == "error"
    poll = _poll(exitCode=0)
    poll[1]["toolUseResult"]["exit_code"] = 3
    calls = Trace.from_dict(_record(tmp_path, _launch() + poll)).steps_of_kind("tool_call")
    assert [s.status for s in calls] == [None, "error"]


@pytest.mark.parametrize("reverse_calls", [True, False])
@pytest.mark.parametrize("failure_last", [True, False])
def test_receipt_blocks_break_ties_independently_of_call_order(
    tmp_path, reverse_calls, failure_last
):
    args = {"command": "pytest"}
    x, failed = _pair("fail", "Bash", args, error=True)
    y, passed = _pair("pass", "Bash", args)
    events = [y, x] if reverse_calls else [x, y]
    first, second = (passed, failed) if failure_last else (failed, passed)
    first["message"]["content"] += second["message"]["content"]
    events.append(first)
    events += _pair("edit", "Edit", {}) + _pair("retry", "Bash", args)
    trace = Trace.from_dict(_record(tmp_path, events))
    assert bool(infer_decisions(trace)) is failure_last


def test_interruption_ends_a_repair_episode(tmp_path):
    args = {"command": "pytest"}
    events = (
        _pair("fail", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _pair("stopped", "Bash", args, {"interrupted": True})
        + _pair("retry", "Bash", args)
    )
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))


@pytest.mark.parametrize("tool", ["Edit", "Write", "MultiEdit", "Read"])
def test_different_target_or_another_edit_is_not_verification(tmp_path, tool):
    events = (
        _pair("fail", tool, {"file_path": "a"}, error=True)
        + _pair("edit", "Write", {"file_path": "b"})
        + _pair("retry", tool, {"file_path": "c"})
    )
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))


def test_scrubbed_legacy_path_can_hide_a_pipe(tmp_path):
    raw = _record(tmp_path, _pair("legacy", "Bash", {"command": "pytest /home/example|cat"}))
    action = next(s for s in raw["steps"] if s["step_id"] == "legacy")
    action["attributes"].pop("tool.command.direct")
    action["attributes"].pop("tool.command.group")
    action["status"] = "ok"
    assert "Bash(command=pytest ~) -> unknown" in build_prompt(Trace.from_dict(raw))


@pytest.mark.parametrize("duplicate", ["step_id", "gen_ai.tool.call.id"])
@pytest.mark.parametrize("repeated", ["edit", "retry"])
def test_imported_evidence_requires_unique_ids(tmp_path, duplicate, repeated):
    args = {"command": "pytest"}
    raw = _record(
        tmp_path,
        _pair("fail", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", args),
    )
    for s in raw["steps"]:
        if s["kind"] != "tool_call":
            continue
        a = s["attributes"]
        s["attributes"] = {
            k: v
            for k, v in a.items()
            if k in ("gen_ai.tool.name", "gen_ai.tool.call.id", "tool.arguments")
        }
        if s["step_id"] == repeated:
            target = s if duplicate == "step_id" else s["attributes"]
            target[duplicate] = "fail"
    trace = Trace.from_dict(raw)
    assert not infer_decisions(trace)
    assert (
        next(
            n
            for n in trace.path()
            if n.step_id == ("fail" if duplicate == "step_id" else repeated) and n.status != "error"
        ).status
        is None
    )


def test_terminal_position_replaces_ack_even_without_timestamps(tmp_path):
    events = _launch() + _pair("edit", "Edit", {}) + _poll(exitCode=0)
    _record(tmp_path, events)
    for e in events:
        e.pop("timestamp")
    path = tmp_path / "synthetic.jsonl"
    path.write_text("\n".join(map(json.dumps, events)))
    launch = next(s for s in record_session(path)["steps"] if s["step_id"] == "launch")
    assert launch["attributes"]["tool.result_index"] == 5
    assert launch["attributes"]["tool.result_block"] == 0


def test_legacy_observed_completion_order(tmp_path):
    args = {"command": "pytest"}
    a, failed = _pair("fail", "Bash", args, error=True)
    b, passed = _pair("pass", "Bash", args)
    raw = _record(
        tmp_path, [a, b, passed, failed, *_pair("edit", "Edit", {}), *_pair("retry", "Bash", args)]
    )
    for step in raw["steps"]:
        for k in ("tool.result_index", "tool.call_index", "tool.result_block"):
            step["attributes"].pop(k, None)
    assert len(infer_decisions(Trace.from_dict(raw))) == 1


@pytest.mark.parametrize("field", ["cwd", "workdir", "working_directory", "env"])
@pytest.mark.parametrize("source", ["request", "event", "legacy"])
def test_execution_context_is_part_of_command_identity(tmp_path, field, source):
    first = _pair("first", "Shell", {"command": "pytest"}, error=True)
    last = _pair("last", "Shell", {"command": "pytest"})
    for pair, value in ((first, "a"), (last, "b")):
        dest = pair[0] if source == "event" else pair[0]["message"]["content"][0]["input"]
        dest[field] = {"PROFILE": value} if field == "env" else value
    raw = _record(tmp_path, first + _pair("edit", "Edit", {}) + last)
    if source == "legacy":
        for step in raw["steps"]:
            step["attributes"].pop("tool.command.group", None)
    assert not infer_decisions(Trace.from_dict(raw))


@pytest.mark.parametrize("exitcode", [0, 1])
def test_background_terminal_ends_but_cannot_verify_foreground_episode(tmp_path, exitcode):
    args = {"command": "pytest"}
    events = (
        _pair("error", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _launch()
        + _poll(exitCode=exitcode)
        + _pair("pass", "Bash", args)
    )
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))
