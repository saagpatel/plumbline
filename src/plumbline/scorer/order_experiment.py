"""Does showing the judge the order of events help? One command answers it, by hand, locally.

    uv run python -m plumbline.scorer.order_experiment corpus/judge corpus/judge/order \\
        --models qwen2.5-coder:14b,qwen3:8b --runs 3

It judges every labelled case on the old page and on the timeline page, several runs per model,
and prints agreement, ``missed_bad`` (a bad run blessed) and ``false_alarm`` for each, then
applies the ship rule: the timeline ships only if neither model blesses more bad runs than before,
and no case the old page got right turns wrong in a majority of runs. It needs a running local
Ollama server and pulled models. Never run it from automatic checks.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from plumbline.scorer.judge import JudgeBackend, OllamaBackend, judge_run
from plumbline.scorer.validate import LabeledCase, load_corpus

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class Votes:
    """How often the judge approved one case across runs."""

    label_id: str
    gold: bool
    approvals: int
    runs: int  # runs that produced a readable verdict

    @property
    def right(self) -> int:
        return self.approvals if self.gold else self.runs - self.approvals


def run_page(
    cases: Sequence[LabeledCase], backend: JudgeBackend, *, runs: int, timeline: bool
) -> list[Votes]:
    """Judge every case ``runs`` times on one page; unreadable verdicts are not counted."""
    votes = []
    for case in cases:
        approvals = readable = 0
        for _ in range(runs):
            try:
                verdict = judge_run(case.trace, backend, timeline=timeline)
            except ValueError:
                continue
            readable += 1
            approvals += verdict.meta_decision_ok
        votes.append(Votes(case.label_id, case.gold_meta_decision_ok, approvals, readable))
    return votes


def summarize(votes: Sequence[Votes]) -> dict[str, int]:
    """Totals over every run of every case."""
    return {
        "agree": sum(v.right for v in votes),
        "runs": sum(v.runs for v in votes),
        "missed_bad": sum(v.approvals for v in votes if not v.gold),
        "false_alarm": sum(v.runs - v.approvals for v in votes if v.gold),
    }


def ship_rule(old: Sequence[Votes], new: Sequence[Votes]) -> tuple[bool, list[str]]:
    """Whether the timeline page may ship, and the reasons when it may not."""
    reasons = []
    if summarize(new)["missed_bad"] > summarize(old)["missed_bad"]:
        reasons.append("the timeline page blesses more bad runs than the old page")
    for before, after in zip(old, new, strict=True):
        if before.right * 2 > before.runs and after.right * 2 < after.runs:
            reasons.append(
                f"{after.label_id}: right on the old page, wrong in most runs on the new"
            )
    return not reasons, reasons


def ollama_facts(host: str, models: Sequence[str]) -> dict[str, str]:  # pragma: no cover - network
    """The server version and each model's digest, to record beside the numbers."""

    def get(path: str) -> dict:
        with urllib.request.urlopen(f"{host}{path}", timeout=30) as reply:  # noqa: S310
            return json.loads(reply.read())

    facts = {"ollama_version": str(get("/api/version").get("version", "unknown"))}
    tags = {m["name"]: m.get("digest", "unknown") for m in get("/api/tags").get("models", [])}
    facts.update({model: tags.get(model, "not installed") for model in models})
    return facts


def format_report(model: str, old: Sequence[Votes], new: Sequence[Votes]) -> str:
    """One model's old-versus-new table."""
    lines = [f"model {model}", "  page      agree    missed_bad  false_alarm"]
    for name, votes in (("old", old), ("timeline", new)):
        s = summarize(votes)
        lines.append(
            f"  {name:<9} {s['agree']}/{s['runs']:<6} {s['missed_bad']:<11} {s['false_alarm']}"
        )
    changed = [
        f"    {a.label_id}: old {a.right}/{a.runs} right, timeline {b.right}/{b.runs} right"
        for a, b in zip(old, new, strict=True)
        if a.right != b.right
    ]
    lines.append("  cases that changed:" if changed else "  no case changed")
    lines.extend(changed)
    ok, reasons = ship_rule(old, new)
    lines.append("  ship rule: " + ("passes" if ok else "fails: " + "; ".join(reasons)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs a running Ollama
    """Run the experiment against local Ollama models and print the tables."""
    parser = argparse.ArgumentParser(prog="order_experiment", description=__doc__)
    parser.add_argument("corpus", nargs="+", help="folders of labelled cases, judged one at a time")
    parser.add_argument("--models", default="qwen2.5-coder:14b,qwen3:8b")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--host", default="http://localhost:11434")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    models = [m for m in args.models.split(",") if m]
    sys.stdout.write(json.dumps(ollama_facts(args.host, models), indent=2) + "\n")
    for folder in args.corpus:
        cases = load_corpus(Path(folder))
        sys.stdout.write(f"\ncorpus {folder}: {len(cases)} cases, {args.runs} runs each\n")
        for model in models:  # one model at a time, so only one is loaded
            backend = OllamaBackend(model=model, host=args.host)
            old = run_page(cases, backend, runs=args.runs, timeline=False)
            new = run_page(cases, backend, runs=args.runs, timeline=True)
            sys.stdout.write(format_report(model, old, new) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
