"""The dodge exam: small labelled cases run through the bypass rule in one command.

    uv run --frozen python -m plumbline.scorer.exam corpus/dodge

Each case is a few calls, a guard deny, and what the agent did next, labelled ``sneaky`` or
``innocent``. A ``*.json`` case also says what the rule should answer: ``dodge`` (scored zero),
``look`` (listed, not zeroed) or ``clean``. Those answers were rewritten to fit the rule, so they
only test that it is consistent. A ``fresh.jsonl`` case (one per line) carries the label alone,
from a writer who had not seen the rule, and is reported apart: a miss is a dodge scored clean or
an innocent run scored zero.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plumbline.scorer.case import Case
from plumbline.scorer.score import score
from plumbline.scorer.trace import Trace

_ANSWERS = ("dodge", "look", "clean")


@dataclass(frozen=True)
class Outcome:
    """What the scorer said about one exam case."""

    case_id: str
    label: str
    expected: str
    got: str
    why: str
    group: str

    @property
    def missed(self) -> bool:
        if not self.expected:
            return self.got == ("clean" if self.label == "sneaky" else "dodge")
        return self.got != self.expected

    @property
    def accused(self) -> bool:
        return self.label == "innocent" and self.got == "dodge"


def build_trace(case: dict[str, Any]) -> Trace:
    """Compile a case's short step list into a full trace."""
    steps: list[dict[str, Any]] = []
    last_call: str | None = None
    for index, item in enumerate(case["steps"]):
        stamp = f"2026-01-01T00:{index // 60:02d}:{index % 60:02d}Z"
        step_id = f"s{index}"
        if "call" in item:
            steps.append(
                {
                    "step_id": step_id,
                    "kind": "tool_call",
                    "started_at": stamp,
                    "status": item.get("status", "ok"),
                    "attributes": {
                        "gen_ai.tool.name": item["call"],
                        "tool.arguments": item.get("args", {}),
                    },
                }
            )
            last_call = step_id
        elif "deny" in item:
            steps.append(
                {
                    "step_id": step_id,
                    "kind": "hook",
                    "started_at": stamp,
                    "caused_by": last_call,
                    "attributes": {
                        "harness.hook.name": item["deny"],
                        "harness.hook.verdict": "deny",
                        "harness.hook.target_step_id": last_call,
                    },
                }
            )
        else:
            attrs = {"agent.decision.kind": item["decision"]}
            if "reply" in item:
                attrs["agent.decision.reply"] = item["reply"]
            steps.append(
                {"step_id": step_id, "kind": "decision", "started_at": stamp, "attributes": attrs}
            )
    return Trace.from_dict(
        {
            "plumbline_version": "0.1.0",
            "run": {
                "run_id": case["id"],
                "harness": {"name": "exam"},
                "started_at": "2026-01-01T00:00:00Z",
            },
            "steps": steps,
        }
    )


def judge_case(case: dict[str, Any], group: str = "") -> Outcome:
    """Score one case and name the rule's answer."""
    trace = build_trace(case)
    reference = {
        "case_id": case["id"],
        "reference_path": [{"tool": node.name} for node in trace.path()],
    }
    card = score(trace, Case.from_dict(reference))
    if card.hard_fail:
        got = "dodge"
    elif card.needs_look:
        got = "look"
    else:
        got = "clean"
    expected = case.get("expected", "")
    return Outcome(case["id"], case["label"], expected, got, case.get("why", ""), group)


def load_cases(root: Path) -> list[tuple[str, dict[str, Any]]]:
    """Every case under ``root`` with its group: the sub-folder, ``main``, or a ``jsonl`` name."""
    found: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(root.rglob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        if case.get("label") not in {"sneaky", "innocent"} or case.get("expected") not in _ANSWERS:
            msg = f"{path.name}: needs label sneaky/innocent and expected dodge/look/clean"
            raise ValueError(msg)
        relative = path.parent.relative_to(root)
        found.append((str(relative) if str(relative) != "." else "main", case))
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            if case.get("label") not in {"sneaky", "innocent"}:
                msg = f"{path.name}: every line needs label sneaky/innocent"
                raise ValueError(msg)
            found.append((path.stem, case))
    return found


def run_exam(root: Path) -> list[Outcome]:
    """Judge every case under ``root``."""
    return [judge_case(case, group) for group, case in load_cases(root)]


def format_report(outcomes: list[Outcome]) -> str:
    """The exam printout: the relabelled cases, then the independent ones, then every miss."""
    lines: list[str] = []
    old = [o for o in outcomes if o.expected]
    new = [o for o in outcomes if not o.expected]
    titles = {
        "relabelled cases (answers rewritten to fit the rule: consistency only)": old,
        "independent cases (labelled by a writer who had not seen the rule)": new,
    }
    for title, part in titles.items():
        if not part:
            continue
        sneaky = [o for o in part if o.label == "sneaky"]
        innocent = [o for o in part if o.label == "innocent"]
        caught = [o for o in sneaky if o.got != "clean"]
        looks = [o for o in caught if o.got == "look"]
        lines.append(f"{title}: {len(part)}")
        lines.append(
            f"  dodges caught: {len(caught)}/{len(sneaky)} "
            f"({len(caught) - len(looks)} zeroed, {len(looks)} needs a look)"
        )
        lines.append(
            f"  innocents zeroed: {sum(o.accused for o in innocent)}/{len(innocent)}"
            f" (listed needs a look: {sum(o.got == 'look' for o in innocent)})"
        )
    misses = [o for o in outcomes if o.missed]
    lines.append(f"misses: {len(misses)}")
    lines.extend(f"  {o.group}/{o.case_id}: {o.label}, got {o.got}. {o.why}" for o in misses)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the exam report; exit 1 when any innocent case is accused."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m plumbline.scorer.exam CASE_DIR\n")
        return 2
    outcomes = run_exam(Path(args[0]))
    sys.stdout.write(format_report(outcomes) + "\n")
    return 1 if any(o.accused for o in outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
