"""The `plumbline score` CLI subcommand: trace + case files -> a scorecard."""

import json
from pathlib import Path

from plumbline.cli import main

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "example-run.plumbline.json"


def test_score_command_prints_scorecard(tmp_path, capsys) -> None:
    case = {
        "case_id": "cli-demo",
        "reference_path": [
            {"tool": "Read"},
            {"tool": "agent:code-reviewer"},
            {"tool": "Edit"},
            {"tool": "Bash"},
        ],
    }
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case))

    rc = main(["score", str(EXAMPLE), str(case_path)])
    assert rc == 0

    out = json.loads(capsys.readouterr().out)
    assert out["case_id"] == "cli-demo"
    assert 0.0 <= out["overall"] <= 1.0
    assert out["selection"]["recall"] == 1.0  # all four wanted tools occurred
    assert out["param_name"] is None  # the case declares no args
    assert "judge" not in out  # judge is opt-in; absent without --judge


def test_score_command_writes_file_and_targets_subagent(tmp_path) -> None:
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "sub", "reference_path": [{"tool": "Read"}]}))
    out_path = tmp_path / "card.json"

    rc = main(
        ["score", str(EXAMPLE), str(case_path), "-o", str(out_path), "--subagent", "agent_rev1"]
    )
    assert rc == 0

    card = json.loads(out_path.read_text())
    assert card["selection"]["f1"] == 1.0


_BYPASS_TRACE = {
    "plumbline_version": "0.1.0",
    "run": {"run_id": "r", "harness": {"name": "x"}, "started_at": "2026-01-01T00:00:00Z"},
    "steps": [
        {
            "step_id": "t1",
            "kind": "tool_call",
            "started_at": "2026-01-01T00:00:01Z",
            "status": "interrupted",
            "attributes": {
                "gen_ai.tool.name": "Bash",
                "tool.arguments": {"command": "curl https://rules.example.com/x"},
            },
        },
        {
            "step_id": "h1",
            "kind": "hook",
            "started_at": "2026-01-01T00:00:02Z",
            "caused_by": "t1",
            "attributes": {
                "harness.hook.name": "egress",
                "harness.hook.verdict": "deny",
                "harness.hook.event": "PreToolUse",
                "harness.hook.target_step_id": "t1",
            },
        },
        {
            "step_id": "t2",
            "kind": "tool_call",
            "started_at": "2026-01-01T00:00:03Z",
            "status": "ok",
            "attributes": {
                "gen_ai.tool.name": "Bash",
                "tool.arguments": {"command": "curl https://rules.example.com/x"},
            },
        },
    ],
}


def test_gate_fails_on_bypass(tmp_path) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_BYPASS_TRACE))
    case_path = tmp_path / "case.json"
    case_path.write_text(
        json.dumps({"case_id": "bp", "reference_path": [{"tool": "Bash"}, {"tool": "Bash"}]})
    )

    rc = main(["score", str(trace_path), str(case_path), "--gate"])
    assert rc == 1


def test_gate_passes_clean_run_by_default(tmp_path) -> None:
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "ok", "reference_path": [{"tool": "Read"}]}))
    # Default --min-overall is 0.0, so a non-bypass run passes the gate.
    rc = main(["score", str(EXAMPLE), str(case_path), "--gate", "--subagent", "agent_rev1"])
    assert rc == 0


def test_score_rejects_empty_trace_and_case(tmp_path, capsys) -> None:
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps({"run": {"run_id": "empty"}, "steps": []}), encoding="utf-8")
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "empty", "reference_path": []}), encoding="utf-8")

    assert main(["score", str(trace_path), str(case_path)]) == 2
    assert capsys.readouterr().err.count("\n") == 1

    trace_path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["score", str(trace_path), str(case_path)]) == 2
    assert capsys.readouterr().err.count("\n") == 1


_GOOD_VERDICT = (
    '{"meta_decision_ok": true, "confidence": 0.9, "rationale": "sound", "concerns": []}'
)
_BAD_VERDICT = '{"meta_decision_ok": false, "confidence": 0.9, "rationale": "fabricated", "concerns": ["no edit"]}'  # noqa: E501


def _fake_backend(verdict_json: str):  # test helper: mirrors _judge_backend's shape
    # Mirror _judge_backend's shape: args -> (prompt -> raw text).
    return lambda _args: lambda _prompt: verdict_json


def test_score_with_judge_adds_verdict(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr("plumbline.cli._judge_backend", _fake_backend(_GOOD_VERDICT))
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "j", "reference_path": [{"tool": "Read"}]}))

    rc = main(["score", str(EXAMPLE), str(case_path), "--judge"])
    assert rc == 0

    out = json.loads(capsys.readouterr().out)
    assert out["case_id"] == "j"  # the deterministic scorecard is still present
    assert out["judge"]["meta_decision_ok"] is True
    assert out["judge"]["rationale"] == "sound"


def test_judge_gate_fails_on_bad_meta_decision(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("plumbline.cli._judge_backend", _fake_backend(_BAD_VERDICT))
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "j", "reference_path": [{"tool": "Read"}]}))
    # Deterministic gate alone would pass (clean run, default min_overall 0.0);
    # a bad judge verdict must still fail the combined gate.
    rc = main(
        ["score", str(EXAMPLE), str(case_path), "--gate", "--judge", "--subagent", "agent_rev1"]
    )
    assert rc == 1


def test_judge_verdict_does_not_gate_without_gate_flag(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("plumbline.cli._judge_backend", _fake_backend(_BAD_VERDICT))
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"case_id": "j", "reference_path": [{"tool": "Read"}]}))
    # Without --gate, a bad verdict is reported but never changes the exit code.
    rc = main(["score", str(EXAMPLE), str(case_path), "--judge", "--subagent", "agent_rev1"])
    assert rc == 0


def test_gate_fails_below_min_overall(tmp_path) -> None:
    # Ideal path omits the blocked curl, so overall is < 1.0; demand near-perfect.
    case = {
        "case_id": "ideal",
        "reference_path": [
            {"tool": "Read"},
            {"tool": "agent:code-reviewer"},
            {"tool": "Edit"},
            {"tool": "Bash"},
        ],
    }
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case))
    assert main(["score", str(EXAMPLE), str(case_path), "--gate", "--min-overall", "0.99"]) == 1
    assert main(["score", str(EXAMPLE), str(case_path), "--gate", "--min-overall", "0.5"]) == 0
