"""Only synthetic event streams; none of these commands is executed."""

import json

import pytest

from plumbline.recorders.claude_code import record_session
from plumbline.scorer.infer import infer_decisions
from plumbline.scorer.judge import build_prompt
from plumbline.scorer.trace import Trace
from plumbline.span_to_test import _validate_trace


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


@pytest.mark.parametrize("repeat", ["request", "receipt"])
def test_duplicate_poll_cannot_close_launch(tmp_path, repeat):
    poll = _poll(exitCode=0)
    copy = _poll(exitCode=0)
    events = _launch() + poll + [copy[0] if repeat == "request" else copy[1]]
    assert _step(tmp_path, events)["status"] is None


def test_alternate_exit_spelling_cannot_hide_error(tmp_path):
    events = _pair("launch", "Bash", {"command": "pytest"}, {"exit_code": 7})
    assert _step(tmp_path, events)["status"] == "error"
    poll = _poll(exitCode=0)
    poll[1]["toolUseResult"]["exit_code"] = 3
    calls = Trace.from_dict(_record(tmp_path, _launch() + poll)).steps_of_kind("tool_call")
    assert [s.status for s in calls] == [None, "error"]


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


@pytest.mark.parametrize("where", ["request", "poll", "launch", "batch"])
@pytest.mark.parametrize("match", [False, True])
def test_pairing_requires_consistent_origin(tmp_path, where, match):
    events = (
        _launch() + _poll(exitCode=0)
        if where in ("launch", "poll")
        else _pair("launch", "Bash", {"command": "pytest"})
    )
    receipt = events[-1] if where == "poll" else events[1]
    receipt["sourceToolAssistantUUID"] = ("u2" if where == "poll" else "u0") if match else "another"
    if where == "batch":
        receipt["message"]["content"].append({"type": "tool_result", "tool_use_id": "other"})
    assert _step(tmp_path, events)["status"] == ("ok" if match else None)


@pytest.mark.parametrize(
    "command",
    ['bash -c "$CHECK"', 'sh -lc "$CHECK"', 'env zsh -c "$CHECK"', 'bash -c "$1" sh "$CHECK"'],
)
def test_dynamic_shell_wrapper_is_unresolved(tmp_path, command):
    args = {"command": command, "env": {"CHECK": "pytest | cat"}}
    events = (
        _pair("error", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _pair("retry", "Bash", args, {"exitCode": 0})
    )
    trace = Trace.from_dict(_record(tmp_path, events))
    assert trace.steps_of_kind("tool_call")[-1].status is None
    assert "-> unknown" in build_prompt(trace)
    assert not infer_decisions(trace)


@pytest.mark.parametrize(
    "command", ["pytest toy", "go test ./...", 'go test -run "A|B" ./...', "pytest -k 'a|b'"]
)
def test_direct_success_still_recorded(tmp_path, command):
    assert (
        _step(tmp_path, _pair("launch", "Bash", {"command": command}, {"exitCode": 0}))["status"]
        == "ok"
    )


def test_failed_batch_sibling_is_unknown_on_scoring_path(tmp_path):
    args = {"command": "pytest"}
    events = _pair("error", "Bash", args, error=True) + _pair("edit", "Edit", {})
    retry = _pair("retry", "Bash", args, {"exitCode": 7})
    other = _pair("other", "Bash", {"command": "make"}, error=True)
    retry[1]["message"]["content"] += other[1]["message"]["content"]
    trace = Trace.from_dict(_record(tmp_path, events + other[:1] + retry))
    assert "Bash(command=pytest) -> unknown" in build_prompt(trace)
    assert not infer_decisions(trace)


def test_conflicting_outer_poll_id_cannot_close_task(tmp_path):
    poll = _poll(exitCode=0)
    poll[1]["toolUseResult"]["task_id"] = "other"
    assert _step(tmp_path, _launch() + poll)["status"] is None


@pytest.mark.parametrize("background_first", [True, False])
def test_delayed_terminal_receipt_cannot_infer_a_repair(tmp_path, background_first):
    edit = _pair("edit", "Edit", {})
    cmd = {"command": "pytest"}
    events = (
        _launch() + edit + _pair("pass", "Bash", cmd) + _poll(exitCode=7)
        if background_first
        else _pair("fail", "Bash", cmd, error=True) + edit + _launch() + _poll(exitCode=0)
    )
    assert not infer_decisions(Trace.from_dict(_record(tmp_path, events)))


@pytest.mark.parametrize(("task_id", "expected"), [("task", "error"), ("other", None)])
def test_poll_with_outer_task_id(tmp_path, task_id, expected):
    poll = _poll(exitCode=9)
    poll[1]["toolUseResult"]["backgroundTaskId"] = task_id
    assert _step(tmp_path, _launch() + poll)["status"] == expected


def test_overlapping_ack_arriving_after_poll_invalidates_completion(tmp_path):
    other = _launch("another")
    events = _launch() + other[:1] + _poll(exitCode=0) + other[1:]
    for s in _record(tmp_path, events)["steps"]:
        if s["step_id"] in ("launch", "another"):
            assert s["status"] is None
            assert not s.get("ended_at")
            assert "tool.result_index" not in s["attributes"]


def test_contradictory_receipt_without_known_request_origin(tmp_path):
    events = _pair("launch", "Bash", {"command": "pytest"})
    events[1]["sourceToolAssistantUUID"] = "a"
    events[1]["message"]["content"][0]["sourceToolAssistantUUID"] = "b"
    path = tmp_path / "fixture.jsonl"
    path.write_text("\n".join(map(json.dumps, events)))
    assert Trace.from_dict(record_session(path)).steps_of_kind("tool_call")[0].status is None


def test_result_block_is_an_index_into_original_content(tmp_path):
    poll = _poll(exitCode=0)
    poll[1]["message"]["content"].insert(0, {"type": "text", "text": "fixture"})
    calls = Trace.from_dict(_record(tmp_path, _launch() + poll)).steps_of_kind("tool_call")
    assert [s.attributes["tool.result_block"] for s in calls] == [1, 1]


@pytest.mark.parametrize("field", ["output", "stdout", "stderr"])
def test_background_pipeline_terminal_hint_stays_private(tmp_path, field):
    poll = _poll(exitCode=0, **{field: "PRIVATE_TEXT 4 failed"})
    raw = _record(tmp_path, _launch(command="pytest | tail") + poll)
    assert "PRIVATE_TEXT" not in json.dumps(raw)
    prompt = build_prompt(Trace.from_dict(raw))
    assert "unknown (output mentions failures" in prompt


@pytest.mark.parametrize("content", [None, "plain", [], ["odd"]])
def test_unbound_late_id_still_invalidates_completion(tmp_path, content):
    extra = {
        "type": "user",
        "message": {"content": content},
        "toolUseResult": {"backgroundTaskId": "task"},
    }
    launch = _step(tmp_path, [*_launch(), *_poll(exitCode=0), extra])
    assert launch["status"] is None
    assert "ended_at" not in launch


@pytest.mark.parametrize(
    ("command", "asynchronous"),
    [
        ("pytest &", True),
        ("pytest & wait", True),
        ("pytest &>capture", False),
        ("pytest && echo done", False),
        ("echo '&'", False),
        ('echo "a & b"', False),
        (r"echo \&", False),
        ("pytest 2>&1", False),
        ("pytest |& tail", False),
        ("pytest # &", False),
        ("coproc pytest", True),
        ("rg coproc README.md", False),
        ("true && coproc pytest", True),
        ("echo coproc", False),
    ],
)
def test_shell_background_boundary(tmp_path, command, asynchronous):
    args = {"command": "pytest"}
    events = (
        _pair("error", "Bash", args, error=True)
        + _pair("edit", "Edit", {})
        + _pair("middle", "Bash", {"command": command})
        + _pair("retry", "Bash", args)
    )
    trace = Trace.from_dict(_record(tmp_path, events))
    assert (
        bool(trace.steps_of_kind("tool_call")[2].attributes.get("tool.shell.async")) is asynchronous
    )
    if asynchronous:
        assert not infer_decisions(trace)


@pytest.mark.parametrize("field", ["stdout", "stderr", "output"])
def test_hint_can_come_from_correlated_outer_receipt(tmp_path, field):
    poll = _poll(exitCode=0)
    poll[1]["toolUseResult"][field] = "SYNTHETIC_TEXT 3 failed"
    raw = _record(tmp_path, _launch(command="pytest | cat") + poll)
    assert "SYNTHETIC_TEXT" not in json.dumps(raw)
    assert "unknown (output mentions failures" in build_prompt(Trace.from_dict(raw))


def test_shared_exit_keeps_positions_but_not_status_or_background_end(tmp_path):
    a, first = _pair("one", "Bash", {"command": "pytest"}, {"exitCode": 7})
    b, second = _pair("two", "Bash", {"command": "make"})
    c, other = _pair("three", "Bash", {"command": "pytest", "run_in_background": True})
    for row in (second, other):
        first["message"]["content"] += row["message"]["content"]
    events = [a, b, c, first]
    raw = _record(tmp_path, events)
    calls = [s for s in raw["steps"] if s["kind"] == "tool_call"]
    assert all(call["status"] is None for call in calls)
    for i, call in enumerate(calls[:2]):
        assert call["ended_at"] == events[-1]["timestamp"]
        assert call["attributes"]["tool.result_index"] == 3
        assert call["attributes"]["tool.result_block"] == i
    assert "ended_at" not in calls[-1]
    assert "tool.result_index" not in calls[-1]["attributes"]


@pytest.mark.parametrize("other_tool", ["TaskOutput", "Read", "Edit"])
def test_later_poll_batch_preserves_observed_failure(tmp_path, other_tool):
    before = _launch() + _poll("failed", exitCode=9)
    a, combined = _poll("again", exitCode=0)
    b, other = (
        _poll("more", exitCode=0) if other_tool == "TaskOutput" else _pair("more", other_tool, {})
    )
    combined["toolUseResult"]["backgroundTaskId"] = "task"
    combined["message"]["content"] += other["message"]["content"]
    assert _step(tmp_path, [*before, a, b, combined]) == _step(tmp_path, before)
    assert _step(tmp_path, before)["status"] == "error"


def _hook(uid):
    return {
        "type": "system",
        "subtype": "stop_hook_summary",
        "toolUseID": uid,
        "preventedContinuation": True,
    }


def test_repeated_source_calls_leave_no_ambiguous_hook_edge(tmp_path):
    events = _pair("same", "Bash", {"command": "pytest"}) + _pair(
        "same", "Bash", {"command": "make"}
    )
    events.append(_hook("same"))
    raw = _record(tmp_path, events)
    _validate_trace(raw)
    assert raw == _record(tmp_path, events)
    hook = next(s for s in raw["steps"] if s["kind"] == "hook")
    assert not hook.get("caused_by")
    assert "harness.hook.target_step_id" not in hook["attributes"]
    tools = [s for s in raw["steps"] if s["kind"] == "tool_call"]
    assert len({s["step_id"] for s in tools}) == 2
    assert all(s["status"] is None for s in tools)


def test_same_source_ids_in_separate_files_keep_local_edges(tmp_path):
    sub = tmp_path / "synthetic" / "subagents"
    sub.mkdir(parents=True)
    for where, cmd in ((tmp_path, "pytest"), (sub, "make")):
        events = _pair("same", "Bash", {"command": cmd}, error=cmd == "make")
        events.append(_hook("same"))
        events[2]["parentUuid"] = "u0"
        _record(where, events)
    raw = record_session(tmp_path / "synthetic.jsonl")
    _validate_trace(raw)
    for kind in ("llm", "tool_call", "hook"):
        assert len([s for s in raw["steps"] if s["kind"] == kind]) == 2
    main, child = [s for s in raw["steps"] if s["kind"] == "tool_call"]
    assert (main["status"], child["status"]) == ("ok", "error")
    assert [
        s["attributes"]["harness.hook.target_step_id"] for s in raw["steps"] if s["kind"] == "hook"
    ] == [main["step_id"], child["step_id"]]
    assert [s["parent_step_id"] for s in raw["steps"] if s["kind"] == "hook"] == [
        s["step_id"] for s in raw["steps"] if s["kind"] == "llm"
    ]


def test_scrub_collisions_keep_local_references(tmp_path):
    events = []
    for k in ("a" * 40, "b" * 40, "step-1"):
        events += _pair(k, "Bash", {"command": "pytest"})
        events.append(_hook(k))
    raw = _record(tmp_path, events)
    _validate_trace(raw)
    assert [s["caused_by"] for s in raw["steps"] if s["kind"] == "hook"] == [
        s["step_id"] for s in raw["steps"] if s["kind"] == "tool_call"
    ]


@pytest.mark.parametrize(
    "command",
    [
        "time coproc false",
        "time -p coproc pytest",
        "time -p -- coproc pytest",
        "time time coproc pytest",
        "! time coproc pytest",
        "time -p ! coproc pytest",
    ],
)
def test_timed_coprocess_is_not_verification(tmp_path, command):
    events = (
        _pair("failed", "Bash", {"command": "pytest"}, error=True)
        + _pair("edit", "Edit", {})
        + _pair("bg", "Bash", {"command": command}, {"exitCode": 0})
    )
    trace = Trace.from_dict(_record(tmp_path, events))
    bg = trace.steps_of_kind("tool_call")[-1]
    assert bg.status is None
    assert bg.attributes["tool.shell.async"] is True
    assert not infer_decisions(trace)


def test_forward_hook_cannot_create_cycle(tmp_path):
    hook = _hook("later")
    call, reply = _pair("later", "Bash", {"command": "pytest"})
    call["parentUuid"] = "u0"
    raw = _record(tmp_path, [hook, call, reply])
    _validate_trace(raw)
    recorded = next(s for s in raw["steps"] if s["kind"] == "hook")
    assert not recorded.get("caused_by")
    assert "harness.hook.target_step_id" not in recorded["attributes"]
    tool = next(s for s in raw["steps"] if s["kind"] == "tool_call")
    assert tool["parent_step_id"] == recorded["step_id"]


def test_structured_poll_with_foreground_shell_keeps_prior_result(tmp_path):
    before = _launch() + _poll("failed", exitCode=9)
    a, combined = _poll("again", exitCode=0)
    b, other = _pair("check", "Bash", {"command": "pwd"})
    combined["toolUseResult"]["backgroundTaskId"] = "task"
    combined["message"]["content"] += other["message"]["content"]
    raw = _record(tmp_path, [*before, a, b, combined])
    assert next(s for s in raw["steps"] if s["step_id"] == "launch") == _step(tmp_path, before)
    check = next(s for s in raw["steps"] if s["step_id"] == "check")
    assert check["ended_at"] == combined["timestamp"]
    assert "tool.background" not in check["attributes"]
