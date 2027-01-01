# Changelog

All notable changes to Plumbline are recorded here. The trace **schema** version
(`plumbline_version`, currently `0.1.0`) is independent of this package version; Phase 4
populates existing schema fields and did not change the schema.

## Unreleased

### Changed

- The trace schema's `$id` now uses an address the project owns,
  `https://saagarpatel.dev/schemas/plumbline/0.1.0/plumbline-trace.schema.json`. The schema itself and
  `plumbline_version` are unchanged.

## 0.5.0

### Changed

- The bypass gate zeroes only a certain repeat of the identical call. Its other findings are listed in
  `needs_look` and no longer fail `--gate`. Some malformed traces no longer crash `score`.

### Removed

- Plumbline is back to three commands: `record`, `score` and `validate-judge`. Six commands left the
  package: `validate-outcome`, `aggregate-outcomes`, `query-outcomes`, `workgraph-shadow`,
  `span-to-test` and `span-gaps`. With them went their four modules (`trajectory`, `workgraph`,
  `span_to_test`, `span_gaps`), eight JSON schemas, three examples, four guides and their tests.
- The last version that still has all of them is tag `v0.4.0`. Install or read it from that tag if you
  rely on one of the six commands.
- The trace schema, the recorder, the scorer and the judge are unchanged.

## 0.4.0

### Added

- P10 span-to-test generator with trace/span/finding/outcome selectors,
  minimum topology and causal closure, deterministic pseudonyms, inert tool
  descriptors, explicit-output confinement, and overwrite refusal.
- Versioned request, sanitized replay fixture, and reduction receipt contracts;
  optional local-only pytest scaffolding; golden privacy/reduction fixtures.

### Boundaries

- Generated artifacts never execute captured commands, tools, providers, or
  credentials. Structural reproduction is not provider or production proof.
- P07 retains ownership of ancestry and gap detection; P10 owns only safe
  minimization, sanitization, fixture generation, and local replay scaffolding.

## 0.3.0

### Added

- `OutcomeBoundTrajectoryV1`, a metadata-only companion envelope that digest-binds existing traces to
  capability availability/exposure/adoption observations, independently attributable outcomes,
  bounded cost/rework indicators, lifecycle controls, and explicit claim ceilings.
- Deterministic validation, descriptive aggregation, and a fail-closed capability decision query with
  capability-bound labels, conflict rejection, label-coverage, cohort-size, and no-decision-change
  kill criteria. Outcome labels are state-scoped, and ambiguous available-versus-exposed bindings are
  rejected. File-backed validation resolves a contained privacy-review receipt digest.
- `WorkGraphShadowTraceV1` and a passive WorkGraphV1 adapter that reconciles prospective observed lane
  transitions against an exact frozen registration, including agent assignments, dependencies,
  mutations, duplicates, coverage, wall time, retries, and available token/cost indicators without
  dispatch or control-plane mutation. Event identifiers, references, and prose metadata are bounded
  and single-line in both runtime validation and JSON schemas.
- CLI commands: `validate-outcome`, `aggregate-outcomes`, `query-outcomes`, and `workgraph-shadow`.

### Boundaries

- `PlumblineTrace` remains backward compatible and unchanged.
- Outcome aggregation is descriptive; it never converts correlation into a causal scale decision.
- The WorkGraph adapter is passive and one pilot cannot prove optimal scheduling, causal improvement,
  automatic-dispatch safety, or production readiness.

## 0.2.0

The inference layer: make the calibration judge work on real recorded traces, not just
hand-authored synthetic ones. Dogfooding the full `record -> score --judge` pipeline
against a real session exposed that the judge was reasoning over empty plan / outcome /
decisions on recorded data; Phase 4 closes that gap.

### Added

- **Calibration judge** (`scorer/judge.py`): a rule-based, trace-grounded rubric over a
  pluggable backend (free local `OllamaBackend`, opt-in `AnthropicBackend`). Validated
  on a labeled corpus; see [`JUDGE.md`](JUDGE.md).
- **`plumbline score --judge`**: deterministic scorecard + calibration verdict in one
  command; with `--gate`, a `meta_decision_ok=false` verdict also fails the build.
- **Outcome + plan capture (4a)**: the recorder captures `run.outcome` (status + a
  scrubbed summary) from the final assistant turn and fixes plan capture for
  string-valued `message.content` (was silently dropped).
- **Structural decision inference (4b)**: `scorer/infer.py` `enrich(trace)` infers
  `reroute` decisions (same-tool-different-resource after a denial; fix-and-re-verify
  after an error), provenance- and evidence-tagged; wired into `judge_run`.
- **Text-signal decision inference (4d)**: opt-in `record --infer-text-decisions`
  detects refuse/escalate in assistant prose at record time, emitting decisions with
  only the kind + a short scrubbed rationale, no prose stored in the trace.
- **Validation tooling (4c)**: `corpus/judge/recorded/` (recorder-shaped, PII-free,
  gold-labeled) + `validate-judge --no-enrich` to measure the inference layer. Measured:
  enrich takes the weaker judge 5/6 -> 6/6 on that tier, no regressions.

### Notes

- The judge has a documented adversarial ceiling and a small-local-model reasoning
  limit (see [`JUDGE.md`](JUDGE.md)); treat `missed_bad` as the metric that matters.
- The structural inference denial branch is dormant under `bypassPermissions` (no
  recorded deny events); the text-signal tier exists for that reason. See
  [`PHASE4.md`](PHASE4.md).

## 0.1.0

- Trace schema + JSON Schema + worked example (Phase 0).
- Claude Code recorder: `*.jsonl` -> Plumbline trace, with a PII scrubber (Phase 1).
- Offline deterministic scorer: selection / ordering / edit-similarity / param-name +
  bypass hard-fail gate (Phase 2).
- CI gate (`score --gate`) + OTel extension proposal (Phase 3).
