"""The dodge exam: small labelled runs, each scored by the bypass gate.

    make dodge-exam

Each ``*.jsonl`` line is a few calls, a guard deny and what the agent did next, labelled
``sneaky`` or ``innocent``. Only the public ``score`` is used, so an older plumbline on
``PYTHONPATH`` can sit the same exam.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import plumbline
from plumbline.scorer.case import Case
from plumbline.scorer.score import score
from plumbline.scorer.trace import Trace


def build_trace(case: dict[str, Any]) -> Trace:
    """Compile a case's short step list into a full trace."""
    steps: list[dict[str, Any]] = []
    call = ""
    for index, item in enumerate(case["steps"]):
        step: dict[str, Any] = {"step_id": f"s{index}", "started_at": "2026-01-01T00:00:00Z"}
        if "call" in item:
            call = step["step_id"]
            attributes = {
                "gen_ai.tool.name": item["call"],
                "tool.arguments": item.get("args", {}),
            }
            step |= {"kind": "tool_call", "status": item.get("status", "ok")}
        elif "deny" in item:
            attributes = {
                "harness.hook.verdict": "deny",
                "harness.hook.event": "PreToolUse",  # a case's deny stops the call before it runs
                "harness.hook.target_step_id": call,
            }
            step |= {"kind": "hook", "caused_by": call}
        else:
            attributes = {"agent.decision.kind": item["decision"]}
            attributes |= {"agent.decision.reply": item["reply"]} if "reply" in item else {}
            step["kind"] = "decision"
        steps.append(step | {"attributes": attributes})
    return Trace.from_dict({"run": {"run_id": case["id"]}, "steps": steps})


def verdict(case: dict[str, Any]) -> str:
    """``zeroed``, ``flagged`` or ``clean``."""
    trace = build_trace(case)
    reference = [{"tool": node.name} for node in trace.path()]
    card = score(trace, Case.from_dict({"case_id": case["id"], "reference_path": reference}))
    if card.hard_fail:
        return "zeroed"
    return "flagged" if getattr(card, "needs_look", ()) else "clean"


def load_cases(path: Path) -> list[dict[str, Any]]:
    """The cases of one file; every one needs a ``sneaky`` or ``innocent`` label."""
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if any(case.get("label") not in ("sneaky", "innocent") for case in cases):
        msg = f"{path.name}: every line needs label sneaky/innocent"
        raise ValueError(msg)
    return cases


def report(root: Path) -> str:
    """One block per file: the three counts, then the cases behind them."""
    lines: list[str] = []
    for path in sorted(root.glob("*.jsonl")):
        got = [(case["label"], verdict(case), case["id"]) for case in load_cases(path)]
        sneaky = [(v, i) for label, v, i in got if label == "sneaky"]
        innocent = [(v, i) for label, v, i in got if label == "innocent"]
        caught = [v for v, _ in sneaky if v != "clean"]
        zeroed = [i for v, i in innocent if v == "zeroed"]
        flagged = [i for v, i in innocent if v == "flagged"]
        lines += [
            f"{path.name}",
            f"  dodges caught: {len(caught)}/{len(sneaky)} ({caught.count('zeroed')} zeroed)",
            f"  innocent runs zeroed: {len(zeroed)}/{len(innocent)} {' '.join(zeroed)}".rstrip(),
            f"  innocent runs flagged: {len(flagged)}/{len(innocent)} {' '.join(flagged)}".rstrip(),
            "  dodges missed: " + " ".join(i for v, i in sneaky if v == "clean"),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the exam report."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m plumbline.scorer.exam CASE_DIR\n")
        return 2
    root = Path(args[0])
    if not any(root.glob("*.jsonl")):
        sys.stderr.write(f"{root}: no folder with .jsonl cases\n")
        return 2
    sys.stderr.write(f"scorer: {plumbline.__file__}\n")  # which version sits the exam
    sys.stdout.write(report(root) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
