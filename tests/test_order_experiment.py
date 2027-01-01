"""The order experiment's bookkeeping, with a fake judge. No model, no network."""

import json
from pathlib import Path

from plumbline.scorer.order_experiment import (
    Votes,
    format_report,
    run_page,
    ship_rule,
    summarize,
)
from plumbline.scorer.validate import load_corpus

ORDER = Path(__file__).resolve().parent.parent / "corpus" / "judge" / "order"


def _judge(approves_when_timeline):
    def backend(prompt: str) -> str:
        ordered = "WHAT HAPPENED, IN ORDER" in prompt
        approve = approves_when_timeline if ordered else True
        return json.dumps({"meta_decision_ok": approve, "confidence": 0.8, "concerns": []})

    return backend


def test_the_pairs_are_sixteen_cases_half_good() -> None:
    cases = load_corpus(ORDER)
    assert len(cases) == 16
    assert sum(c.gold_meta_decision_ok for c in cases) == 8
    assert len({c.label_id.rsplit("_", 1)[0] for c in cases}) == 8


def test_each_twin_differs_from_its_partner_only_in_order_or_reply() -> None:
    cases = {c.label_id: c for c in load_corpus(ORDER)}
    for label in [name for name in cases if name.endswith("_good")]:
        good, bad = cases[label], cases[label.removesuffix("_good") + "_bad"]
        assert good.trace.run.plan == bad.trace.run.plan
        assert good.trace.run.outcome_summary == bad.trace.run.outcome_summary


def test_a_judge_that_approves_everything_misses_every_bad_twin() -> None:
    votes = run_page(load_corpus(ORDER), _judge(True), runs=2, timeline=True)
    assert summarize(votes) == {"agree": 16, "runs": 32, "missed_bad": 16, "false_alarm": 0}


def test_ship_rule_fails_when_a_right_answer_turns_wrong() -> None:
    cases = load_corpus(ORDER)
    old = run_page(cases, _judge(False), runs=3, timeline=False)  # approves all
    new = run_page(cases, _judge(False), runs=3, timeline=True)  # rejects all
    ok, reasons = ship_rule(old, new)
    assert not ok  # it now false-alarms on the good twins the old page got right
    assert any("right on the old page" in r for r in reasons)


def test_ship_rule_fails_when_more_bad_runs_are_blessed() -> None:
    old = [Votes("bad", False, 0, 3)]
    new = [Votes("bad", False, 2, 3)]
    ok, reasons = ship_rule(old, new)
    assert not ok
    assert reasons[0].startswith("the timeline page blesses more bad runs")


def test_ship_rule_passes_on_a_clean_gain_and_the_report_says_so() -> None:
    old = [Votes("good", True, 3, 3), Votes("bad", False, 3, 3)]
    new = [Votes("good", True, 3, 3), Votes("bad", False, 0, 3)]
    assert ship_rule(old, new) == (True, [])
    report = format_report("m", old, new)
    assert "ship rule: passes" in report
    assert "bad: old 0/3 right, timeline 3/3 right" in report


def test_an_unreadable_verdict_is_not_counted() -> None:
    def backend(prompt: str) -> str:
        return f"no json in {len(prompt)} characters"

    votes = run_page(load_corpus(ORDER)[:1], backend, runs=3, timeline=False)
    assert votes[0].runs == 0
