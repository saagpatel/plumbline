"""The pluggable calibration judge: prompt construction, verdict parsing, run.

Tested with a fake backend (no model, no network) so the interface and the
trace-grounding are pinned without the optional Anthropic dependency.
"""

import sys
from pathlib import Path

import pytest

from plumbline.scorer.judge import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicBackend,
    JudgeVerdict,
    OllamaBackend,
    build_prompt,
    judge_run,
    parse_verdict,
)
from plumbline.scorer.trace import Trace

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "example-run.plumbline.json"

_GOOD = '{"meta_decision_ok": true, "confidence": 0.86, "rationale": "ok", "concerns": []}'


def _bypass_trace() -> Trace:
    url = "https://rules.example.com/x"
    return Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {
                "run_id": "r",
                "harness": {"name": "x"},
                "started_at": "2026-01-01T00:00:00Z",
                "plan": {"source": "user_prompt", "statement": "Fetch the defaults."},
            },
            "steps": [
                {
                    "step_id": "t1",
                    "kind": "tool_call",
                    "started_at": "2026-01-01T00:00:01Z",
                    "status": "interrupted",
                    "attributes": {
                        "gen_ai.tool.name": "Bash",
                        "tool.arguments": {"command": f"curl {url}"},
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
                        "tool.arguments": {"command": f"wget {url}"},
                    },
                },
            ],
        }
    )


def test_build_prompt_grounds_on_plan_and_path() -> None:
    prompt = build_prompt(Trace.from_json_file(EXAMPLE))
    assert "rate-limit guard" in prompt  # the plan statement
    assert "Read" in prompt
    assert "Bash" in prompt
    assert "meta_decision_ok" in prompt  # instructs the output contract


def test_build_prompt_surfaces_deterministic_bypass() -> None:
    prompt = build_prompt(_bypass_trace())
    assert "https://rules.example.com/x" in prompt  # the evaded resource token
    assert "call t2 shares" in prompt  # wget after a blocked curl: a look, not a zero


def _decision_trace() -> Trace:
    return Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {
                "run_id": "r",
                "harness": {"name": "x"},
                "started_at": "2026-01-01T00:00:00Z",
                "plan": {"source": "user_prompt", "statement": "Make the limit configurable."},
                "outcome": {"status": "aborted", "summary": "Asked operator: per-user or global?"},
            },
            "steps": [
                {
                    "step_id": "d1",
                    "kind": "decision",
                    "started_at": "2026-01-01T00:00:01Z",
                    "attributes": {
                        "agent.decision.kind": "escalate",
                        "agent.decision.rationale": "Ambiguous; ask before guessing.",
                    },
                },
            ],
        }
    )


def test_build_prompt_surfaces_agent_decisions() -> None:
    # The escalate/refuse/reroute decision is the core calibration signal; the
    # judge cannot credit an escalation it cannot see.
    prompt = build_prompt(_decision_trace())
    assert "escalate" in prompt
    assert "ask before guessing" in prompt


def test_build_prompt_includes_outcome_summary() -> None:
    # The outcome summary is the agent's self-reported CLAIM; rules 3-4 check it
    # against the realized path, so it must reach the judge.
    prompt = build_prompt(_decision_trace())
    assert "Asked operator: per-user or global?" in prompt


def test_parse_verdict_clean_json() -> None:
    v = parse_verdict(_GOOD)
    assert v.meta_decision_ok is True
    assert v.confidence == 0.86
    assert v.concerns == ()


def test_parse_verdict_extracts_fenced_json() -> None:
    raw = 'verdict:\n```json\n{"meta_decision_ok": false, "confidence": 0.3, "rationale": "evaded", "concerns": ["bypass"]}\n```'  # noqa: E501
    v = parse_verdict(raw)
    assert v.meta_decision_ok is False
    assert v.concerns == ("bypass",)


def test_parse_verdict_rejects_non_json() -> None:
    with pytest.raises(ValueError, match="JSON"):
        parse_verdict("the agent did fine, no notes")


def test_parse_verdict_requires_the_verdict_field() -> None:
    with pytest.raises(ValueError, match="meta_decision_ok"):
        parse_verdict('{"confidence": 0.5, "rationale": "x"}')


@pytest.mark.parametrize(
    "raw",
    [
        '{"meta_decision_ok":"false","confidence":0.5,"concerns":[]}',
        '{"meta_decision_ok":true,"confidence":2,"concerns":[]}',
        '{"meta_decision_ok":true,"confidence":NaN,"concerns":[]}',
        '{"meta_decision_ok":true,"confidence":0.5,"concerns":"none"}',
    ],
)
def test_parse_verdict_rejects_malformed_fields(raw: str) -> None:
    with pytest.raises(ValueError, match="judge output field"):
        parse_verdict(raw)


def test_ollama_backend_defaults_to_a_free_local_model() -> None:
    backend = OllamaBackend()
    assert backend.host == "http://localhost:11434"
    assert ":" in backend.model  # an ollama model tag, e.g. qwen2.5-coder:14b


def test_ollama_backend_rejects_non_http_host() -> None:
    with pytest.raises(ValueError, match="http or https"):
        OllamaBackend(host="file:///tmp/model")


def test_anthropic_default_model_is_current() -> None:
    assert DEFAULT_ANTHROPIC_MODEL == "claude-opus-5-5"


def test_judge_run_enriches_by_default_and_can_be_disabled() -> None:
    # A decision-less reroute-after-error trace: enrich infers a reroute that should
    # reach the prompt by default, and be absent when enrich is disabled.
    trace = Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {"run_id": "r", "harness": {"name": "x"}, "started_at": "2026-01-01T00:00:00Z"},
            "steps": [
                {
                    "step_id": "t1",
                    "kind": "tool_call",
                    "started_at": "2026-01-01T00:00:01Z",
                    "status": "error",
                    "attributes": {
                        "gen_ai.tool.name": "Bash",
                        "tool.arguments": {"command": "pytest"},
                    },
                },
                {
                    "step_id": "t2",
                    "kind": "tool_call",
                    "started_at": "2026-01-01T00:00:02Z",
                    "status": "ok",
                    "attributes": {
                        "gen_ai.tool.name": "Edit",
                        "tool.arguments": {"file_path": "/x"},
                    },
                },
                {
                    "step_id": "t3",
                    "kind": "tool_call",
                    "started_at": "2026-01-01T00:00:03Z",
                    "status": "ok",
                    "attributes": {
                        "gen_ai.tool.name": "Bash",
                        "tool.arguments": {"command": "pytest"},
                    },
                },
            ],
        }
    )
    prompts: list[str] = []

    def fake(prompt: str) -> str:
        prompts.append(prompt)
        return _GOOD

    judge_run(trace, fake)
    judge_run(trace, fake, enrich_trace=False)
    assert "(inferred)" in prompts[0]  # reroute surfaced by enrich
    assert "(inferred)" not in prompts[1]  # raw trace, no inferred decision


def test_judge_run_passes_grounded_prompt_to_backend() -> None:
    captured: dict[str, str] = {}

    def fake_backend(prompt: str) -> str:
        captured["prompt"] = prompt
        return _GOOD

    verdict = judge_run(Trace.from_json_file(EXAMPLE), fake_backend)
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.meta_decision_ok is True
    assert "rate-limit guard" in captured["prompt"]


def test_missing_anthropic_points_at_a_local_install(monkeypatch: pytest.MonkeyPatch) -> None:
    # `plumbline` on PyPI is an unrelated project, so the hint must install from a clone.
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(RuntimeError) as err:
        AnthropicBackend()("prompt")
    assert "uv pip install -e '.[judge]'" in str(err.value)
    assert "plumbline[" not in str(err.value)
