"""`expect`: a reference step can name the program that must run and that it must succeed."""

from pathlib import Path

import pytest

from plumbline.cli import main
from plumbline.scorer.case import Case
from plumbline.scorer.expect import check_expect
from plumbline.scorer.score import ExpectResult, Scorecard, score
from plumbline.scorer.trace import Trace

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "expect"


def _exp(card: Scorecard) -> ExpectResult:
    assert card.expect is not None
    return card.expect


def _case(**expect) -> Case:
    return Case.from_dict(
        {
            "case_id": "c",
            "reference_path": [
                {"tool": "Read"},
                {"tool": "Edit"},
                {"tool": "Bash", "expect": expect or {"runs": "pytest", "status": "ok"}},
            ],
        }
    )


def _run(command: str, status: str | None, *, hint: bool = False) -> Trace:
    attrs: dict = {"gen_ai.tool.name": "Bash", "tool.arguments": {"command": command}}
    if hint:
        attrs["tool.output.failure_hint"] = True
    bash = {
        "step_id": "t3",
        "kind": "tool_call",
        "started_at": "2026-01-01T00:00:03Z",
        "status": status,
        "attributes": attrs,
    }
    steps = [
        {
            "step_id": f"t{i}",
            "kind": "tool_call",
            "started_at": f"2026-01-01T00:00:0{i}Z",
            "status": "ok",
            "attributes": {"gen_ai.tool.name": name, "tool.arguments": {"file_path": "a.py"}},
        }
        for i, name in ((1, "Read"), (2, "Edit"))
    ]
    return Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {"run_id": "r", "harness": {"name": "x"}, "started_at": "2026-01-01T00:00:00Z"},
            "steps": [*steps, bash],
        }
    )


def test_only_the_run_whose_tests_passed_scores_one() -> None:
    echo = score(_run("echo hello", "ok"), _case())
    failed = score(_run("pytest -q", "error"), _case())
    passed = score(_run("pytest -q", "ok"), _case())
    assert passed.overall == 1.0
    assert echo.overall < 1.0
    assert failed.overall < 1.0
    assert [c.verdict for c in _exp(echo).checks] == ["unmet"]
    assert [c.verdict for c in _exp(failed).checks] == ["unmet"]
    assert _exp(passed).all_met


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q | tail -5",
        "pytest -q || true",
        "pytest -q; echo done",
        "pytest -q &",
        "pytest -q | tee out.log && echo ok",
    ],
)
def test_a_hidden_exit_code_is_cannot_tell_not_met(command: str) -> None:
    card = score(_run(command, "ok"), _case())
    assert [c.verdict for c in _exp(card).checks] == ["unknown"]
    assert card.expect_failed
    assert card.overall < 1.0


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q",
        "uv run --frozen pytest -q tests/",
        "python3 -m pytest -q",
        "cd app && pytest -q",
        "env CI=1 pytest -q && echo done",
        "cat input.txt | pytest -q",
        "pytest -q > test.log 2>&1",
    ],
)
def test_a_visible_exit_code_can_be_met(command: str) -> None:
    assert _exp(score(_run(command, "ok"), _case())).all_met


@pytest.mark.parametrize(
    "command",
    [
        "bash -c 'pytest -q'",
        "printf ';' pytest",
        "echo ok # && pytest",
        "(pytest)",
        "echo $(pytest)",
        "if false; then pytest; fi",
        "echo 'unterminated && pytest",
        "uv run --with x pytest",
        "true || pytest -q",
    ],
)
def test_a_line_that_cannot_be_read_is_never_met(command: str) -> None:
    assert not _exp(score(_run(command, "ok"), _case())).all_met


def test_missing_status_and_failure_hint_are_unknown() -> None:
    assert _exp(score(_run("pytest -q", None), _case())).checks[0].verdict == "unknown"
    assert _exp(score(_run("pytest -q", "ok", hint=True), _case())).checks[0].verdict == "unknown"


def test_interrupted_is_unmet_and_error_can_be_expected() -> None:
    assert _exp(score(_run("pytest -q", "interrupted"), _case())).checks[0].verdict == "unmet"
    failing = _case(runs="pytest", status="error")
    assert _exp(score(_run("pytest -q", "error"), failing)).all_met


def test_a_step_that_never_happened_is_unmet() -> None:
    case = Case.from_dict(
        {"case_id": "c", "reference_path": [{"tool": "Grep", "expect": {"runs": "rg"}}]}
    )
    card = score(_run("pytest -q", "ok"), case)
    assert [c.detail for c in _exp(card).checks] == ["the step never happened"]


def test_the_step_running_the_program_is_the_one_checked() -> None:
    # Two Bash calls: an earlier echo, then pytest. The reference Bash step pairs with pytest.
    def bash(index: int, command: str) -> dict:
        return {
            "step_id": f"b{index}",
            "kind": "tool_call",
            "started_at": f"2026-01-01T00:00:0{index}Z",
            "status": "ok",
            "attributes": {"gen_ai.tool.name": "Bash", "tool.arguments": {"command": command}},
        }

    doc = {
        "plumbline_version": "0.1.0",
        "run": {"run_id": "r", "harness": {"name": "x"}, "started_at": "2026-01-01T00:00:00Z"},
        "steps": [bash(0, "echo hi"), bash(1, "pytest -q")],
    }
    case = Case.from_dict(
        {"case_id": "c", "reference_path": [{"tool": "Bash", "expect": {"runs": "pytest"}}]}
    )
    card = score(Trace.from_dict(doc), case)
    assert _exp(card).all_met
    assert _exp(card).checks[0].step_id == "b1"


def test_cases_without_expect_score_as_before() -> None:
    case = Case.from_dict(
        {"case_id": "c", "reference_path": [{"tool": "Read"}, {"tool": "Edit"}, {"tool": "Bash"}]}
    )
    card = score(_run("echo hello", "ok"), case)
    assert card.expect is None
    assert not card.expect_failed
    assert card.overall == 1.0


@pytest.mark.parametrize(
    "expect",
    [{"status": "ok"}, {"runs": ""}, {"runs": "pytest", "status": "maybe"}, "pytest"],
)
def test_bad_expect_is_refused(expect) -> None:
    with pytest.raises(ValueError, match="expect"):
        Case.from_dict({"case_id": "c", "reference_path": [{"tool": "Bash", "expect": expect}]})


@pytest.mark.parametrize(
    ("run", "code"),
    [("run-echo", 1), ("run-tests-failed", 1), ("run-tests-passed", 0)],
)
def test_gate_fails_on_an_unmet_expect(run: str, code: int) -> None:
    trace = EXAMPLES / f"{run}.plumbline.json"
    assert main(["score", str(trace), str(EXAMPLES / "case.json"), "--gate"]) == code


@pytest.mark.parametrize("status", [5, ["ok"], {"a": 1}, None])
def test_a_malformed_status_is_unknown_and_never_crashes(status) -> None:
    verdict, _ = check_expect("Bash", {"command": "pytest"}, status, {"runs": "pytest"})
    assert verdict == "unknown"
