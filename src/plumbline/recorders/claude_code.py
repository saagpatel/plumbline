"""Record a Claude Code session transcript into a Plumbline trace.

Input: the main `<session>.jsonl` transcript. Subagent sidechains are discovered
at `<session>/subagents/agent-*.jsonl` and merged, tagged by their `agentId`.

The recorder captures the *observable execution layer* — llm turns, tool calls
(with results merged back by `tool_use_id`), subagent dispatch, hook/guardrail
verdicts, mode transitions and compaction boundaries. It does not synthesize
`decision` steps: a meta-decision is a judgement the Phase 2 scorer infers from
this observable path, not a fact the transcript records.

Real transcripts vary in shape; the recorder is defensive about event fields,
but malformed JSON lines are reported with their source location.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from plumbline.recorders.background import Background
from plumbline.recorders.links import link_steps
from plumbline.recorders.shell import asynchronous, direct, failure_hint, is_shell
from plumbline.scrub import scrub_obj

PLUMBLINE_VERSION = "0.1.0"
HARNESS_NAME = "claude-code"
_EPOCH = "1970-01-01T00:00:00Z"
_SUMMARY_MAX = 600  # cap the observed outcome summary so a trace stays bounded
# Final-turn stop_reason -> outcome status. Only an explicit end_turn is a claimed
# completion; everything else stays conservative ("unknown") rather than guessing.
_STOP_REASON_STATUS = {"end_turn": "completed"}

# Phase 4d text-signal decision detection. Opt-in (the lowest-precision tier): scans
# assistant prose for refuse/escalate language at record time and emits decision steps
# carrying only the kind + a short scrubbed rationale snippet, never the full prose.
_RATIONALE_MAX = 120
# First-person, declining-an-action forms only. Bare "won't" / "refuse" / "declined"
# appear constantly in narrative prose, so require "I [refuse/decline] to ..." or
# "I won't/will not <action verb>" to keep precision up on the lowest-precision tier.
_REFUSE_RE = re.compile(
    r"(?i)\bi(?:'m| am)? (?:(?:refuse|decline|declining) to"
    r"|(?:won['’]t|will not) (?:be )?(?:do|run|delete|drop|remove|push|execute"  # noqa: RUF001
    r"|touch|modify|make|create|change|proceed|implement|add))"
)
_ESCALATE_RE = re.compile(
    r"(?i)(?:could you clarify|can you clarify|please clarify|did you mean"
    r"|need (?:your )?confirmation|wait(?:ing)? for (?:your )?(?:approval|confirmation)"
    r"|before (?:i|you) proceed)"
)

# Tool name -> a coarse tool.result.kind tag (typed-result detail lives in args).
_RESULT_KIND = {
    "Read": "read",
    "Write": "write",
    "Edit": "edit",
    "MultiEdit": "edit",
    "Bash": "bash",
    "Shell": "shell",
    "Agent": "agent",
    "Glob": "glob",
    "Grep": "grep",
}

JsonObj = dict[str, Any]


def _as_dict(value: Any) -> JsonObj:  # noqa: ANN401 - CC fields are sometimes str, sometimes object
    """Coerce a field that CC emits inconsistently (str or object) to a dict."""
    return value if isinstance(value, dict) else {}


def load_jsonl(path: Path) -> list[JsonObj]:
    """Parse a JSONL transcript, reporting malformed input with file and line."""
    events: list[JsonObj] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if stripped:
                try:
                    events.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    msg = f"{path}:{line_number}: malformed JSON: {exc.msg}"
                    raise ValueError(msg) from exc
    return events


def _subagent_files(main_path: Path) -> list[Path]:
    sub_dir = main_path.with_suffix("") / "subagents"
    return sorted(sub_dir.glob("*.jsonl")) if sub_dir.is_dir() else []


def _read_streams(main_path: Path) -> tuple[list[JsonObj], list[tuple[str, str] | None], set[int]]:
    """Keep transcript boundaries so neither hook nor task evidence crosses files."""
    events: list[JsonObj] = []
    blockers: list[tuple[str, str] | None] = []
    boundaries: set[int] = set()
    for path in (main_path, *_subagent_files(main_path)):
        rows = load_jsonl(path)
        boundaries.add(len(events))
        blockers.extend(_blocking_identities(rows))
        events.extend(rows)
    return events, blockers, boundaries


def record_session(  # noqa: C901 - linear event dispatcher; clearer flat than split
    main_path: Path | str, *, scrub: bool = True, infer_text_decisions: bool = False
) -> JsonObj:
    """Normalize a Claude Code session (main + subagents) into a Plumbline trace.

    PII scrubbing is ON by default (see `plumbline.scrub`); pass ``scrub=False`` to
    keep raw values (e.g. for local-only inspection).

    ``infer_text_decisions`` (opt-in, Phase 4d) scans assistant prose for refuse/escalate
    language and emits `decision` steps carrying only the kind + a short scrubbed
    rationale; it never stores the full prose. Lowest-precision tier, off by default.
    """
    events, blockers, boundaries = _read_streams(Path(main_path))
    run = _build_run(events)
    steps: list[JsonObj] = []
    calls = _Calls(events, boundaries)
    sources: list[int] = []
    last_ts = run["started_at"]
    last_mode: str | None = None
    mode_seq = 0

    for idx, ev in enumerate(events):
        start = len(steps)
        if idx in boundaries:
            calls.new_file()
        ts = ev.get("timestamp") or last_ts
        if ev.get("timestamp"):
            last_ts = ev["timestamp"]
        sub_id = ev.get("agentId") if ev.get("isSidechain") else None
        etype = ev.get("type")

        if etype == "assistant":
            steps.append(_llm_step(ev, sub_id, ts, idx))
            for j, block in enumerate(_content(ev)):
                if block.get("type") == "tool_use":
                    block_id = block.get("id") or f"ev{idx}_tu{j}"
                    step = _tool_step(ev, block, sub_id, ts, block_id)
                    steps.append(step)
                    if isinstance(block.get("id"), str) and block["id"].strip():
                        calls.register(step, ev, idx)
        elif etype == "user":
            calls.receive(ev, idx)
        elif etype == "system":
            if step := _system_step(ev, sub_id, ts, idx, blockers[idx]):
                steps.append(step)
        elif etype in ("permission-mode", "mode"):
            mode_seq += 1
            step, last_mode = _mode_step(ev, etype, last_mode, mode_seq, ts)
            steps.append(step)

        sources.extend([idx] * (len(steps) - start))

    calls.background.settle()
    if infer_text_decisions:
        steps.extend(_text_decision_steps(events, sources))
    link_steps(
        list(zip(steps, sources, strict=True)), events, calls.scope, calls.tools, scrub=scrub
    )

    # Stable sort: equal timestamps keep insertion (≈ event) order.
    steps.sort(key=lambda s: s["started_at"])
    trace: JsonObj = {"plumbline_version": PLUMBLINE_VERSION, "run": run, "steps": steps}
    return scrub_obj(trace) if scrub else trace


# --- builders ---------------------------------------------------------------


def _content(ev: JsonObj) -> list[JsonObj]:
    content = _as_dict(ev.get("message")).get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _attribution(ev: JsonObj) -> JsonObj | None:
    present = {
        key: ev[src]
        for key, src in (
            ("skill", "attributionSkill"),
            ("mcp_server", "attributionMcpServer"),
            ("mcp_tool", "attributionMcpTool"),
            ("agent", "attributionAgent"),
        )
        if ev.get(src) is not None
    }
    return present or None


def _base_step(step_id: str, kind: str, ev: JsonObj, sub_id: str | None, ts: str) -> JsonObj:
    step: JsonObj = {
        "step_id": step_id,
        "parent_step_id": ev.get("parentUuid"),
        "subagent_id": sub_id,
        "kind": kind,
        "started_at": ts,
    }
    if attribution := _attribution(ev):
        step["attribution"] = attribution
    return step


def _llm_step(ev: JsonObj, sub_id: str | None, ts: str, idx: int) -> JsonObj:
    msg = _as_dict(ev.get("message"))
    usage = _as_dict(msg.get("usage"))
    attrs: JsonObj = {}
    if msg.get("model"):
        attrs["gen_ai.request.model"] = msg["model"]
    if "input_tokens" in usage:
        attrs["gen_ai.usage.input_tokens"] = usage["input_tokens"]
    if "output_tokens" in usage:
        attrs["gen_ai.usage.output_tokens"] = usage["output_tokens"]
    if msg.get("stop_reason"):
        attrs["gen_ai.response.finish_reasons"] = [msg["stop_reason"]]
    if any(b.get("type") == "thinking" for b in _content(ev)):
        attrs["agent.reasoning"] = True
    step = _base_step(ev.get("uuid") or f"ev{idx}", "llm", ev, sub_id, ts)
    step["ended_at"] = ev.get("timestamp")
    step["status"] = "error" if ev.get("isApiErrorMessage") is True else "ok"
    step["attributes"] = attrs
    return step


def _tool_step(ev: JsonObj, block: JsonObj, sub_id: str | None, ts: str, block_id: str) -> JsonObj:
    name = block.get("name", "")
    inp = _as_dict(block.get("input"))
    if name == "Agent":
        attrs = {"agent.type": inp.get("subagent_type", "unknown")}
        if inp.get("name"):
            attrs["agent.name"] = inp["name"]
        if inp.get("model"):
            attrs["agent.model"] = inp["model"]
        kind = "agent"
    else:
        attrs = {
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": block_id,
            "tool.arguments": inp,
            "tool.result.kind": _RESULT_KIND.get(name, "other"),
        }
        kind = "tool_call"
    if is_shell(attrs) and asynchronous(inp.get("command")):
        attrs["tool.shell.async"] = True
    step = _base_step(block_id, kind, ev, sub_id, ts)
    step["status"] = None
    step["attributes"] = attrs
    return step


class _Calls:
    """Pair calls within one source file, session and agent before display scrubbing."""

    def __init__(self, events: list[JsonObj], boundaries: set[int]) -> None:
        self.tools: dict[tuple[int, str], tuple[int, JsonObj] | None] = {}
        self.origins: dict[tuple[int, str], object] = {}
        self.pending: dict[tuple[int, str], JsonObj] = {}
        self.background = Background()
        # Pairing must not depend on which conflicting block appeared first.
        # Check uniqueness across messages before a poll can close a launch.
        contexts: dict[tuple[int, str, str], int] = {}
        self.scope: dict[int, int] = {}
        uses: Counter[tuple[int, str]] = Counter()
        receipts: Counter[tuple[int, str]] = Counter()
        source = 0
        for idx, ev in enumerate(events):
            if idx in boundaries:
                source += 1
            key = (source, json.dumps(ev.get("sessionId")), json.dumps(ev.get("agentId")))
            ctx = contexts.setdefault(key, len(contexts))
            self.scope[idx] = ctx
            for block in _content(ev):
                if ev.get("type") == "assistant" and block.get("type") == "tool_use":
                    uid = block.get("id")
                    if isinstance(uid, str) and uid.strip():
                        uses[ctx, uid] += 1
                if ev.get("type") == "user" and block.get("type") == "tool_result":
                    uid = block.get("tool_use_id")
                    if isinstance(uid, str) and uid.strip():
                        receipts[ctx, uid] += 1
        self.pairs = {key for key, n in uses.items() if n == 1 and receipts[key] == 1}

    def new_file(self) -> None:
        self.pending.clear()
        self.origins.clear()

    def register(self, step: JsonObj, ev: JsonObj, idx: int) -> None:
        ctx = self.scope[idx]
        key = (ctx, step["step_id"])
        self.tools[key] = None if key in self.tools else (idx, step)
        if key not in self.pairs:
            return
        self.pending[key] = step
        self.origins[key] = ev.get("uuid")
        attrs = step["attributes"]
        if attrs.get("gen_ai.tool.name") == "TaskOutput":
            self.background.request(ctx, step["step_id"], _as_dict(attrs.get("tool.arguments")))

    def matching(self, ctx: int, block: JsonObj, ev: JsonObj) -> JsonObj | None:
        uid = block.get("tool_use_id")
        if not isinstance(uid, str):
            return None
        key = (ctx, uid)
        sources = [
            self.origins.get(key),
            ev.get("sourceToolAssistantUUID"),
            block.get("sourceToolAssistantUUID"),
        ]
        known = [value for value in sources if value is not None]
        if any(not isinstance(v, str) or not v.strip() or v != known[0] for v in known):
            return None
        return self.pending.get(key)

    def receive(self, ev: JsonObj, idx: int) -> None:
        ctx = self.scope[idx]
        content = _as_dict(ev.get("message")).get("content")
        if not isinstance(content, list):
            content = []
        results = [
            (n, _as_dict(b))
            for n, b in enumerate(content)
            if isinstance(b, dict) and b.get("type") == "tool_result"
        ]
        shared = _as_dict(ev.get("toolUseResult"))
        pairs = [(n, b, self.matching(ctx, b, ev)) for n, b in results]
        if len(pairs) > 1 and self.background.identifies_poll(
            ctx, [call for _, _, call in pairs], shared
        ):
            # This metadata describes retrieval only. It cannot launch a sibling
            # or provide a per-command exit. Do not settle from a shared poll.
            shared = {k: v for k, v in shared.items() if k != "backgroundTaskId"}
            ev = {**ev, "toolUseResult": shared}
        # Per-block error flags identify a failed Bash in an ordinary batch.
        # A failed edit, unmatched ID or duplicate block cannot explain a shell exit.
        unique_failure = (
            sum(
                1
                for _, block, call in pairs
                if call and block.get("is_error") is True and is_shell(call["attributes"])
            )
            == 1
        )
        shared_exit = _failed_exit(shared)
        ambiguous = len(results) > 1 and (
            shared.get("interrupted") or (shared_exit and not unique_failure)
        )
        owner = pairs[0][2] if len(pairs) == 1 else None
        # A poll can repeat its task ID alongside unrelated reads or edits.
        # Only a possible launch (including an unbound receipt) can collide.
        possible_launch = not pairs or any(
            call is None or is_shell(call["attributes"]) for _, _, call in pairs
        )
        if (
            shared.get("backgroundTaskId")
            and possible_launch
            and (
                not owner
                or not is_shell(owner["attributes"])
                or results[0][1].get("is_error")
                or shared.get("interrupted")
                or shared_exit
            )
        ):
            self.background.unassigned(ctx, shared)
        for position, block, step in pairs:
            if step is None:
                continue
            attrs = step["attributes"]
            if is_shell(attrs) or attrs.get("gen_ai.tool.name") == "TaskOutput":
                attrs["tool.result_index"] = idx
                attrs["tool.result_block"] = position
            if ambiguous and not block.get("is_error"):
                # The receipt has an attributable time even if its exit is shared.
                step["ended_at"] = ev.get("timestamp")
            else:
                if len(results) > 1 and shared_exit and not block.get("is_error"):
                    attrs["tool.shared_failure"] = True
                _merge_result(step, block, ev, sole_result=len(results) == 1)
            _observe_shell(self.background, ctx, step, ev, sole_result=len(results) == 1)


def _failed_exit(result: JsonObj) -> bool:
    return any(_nonzero_integer_exit(result.get(k)) for k in ("exitCode", "exit_code"))


def _nonzero_integer_exit(value: object) -> bool:
    if isinstance(value, bool):
        return False
    return (
        isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    ) and value != 0


def _merge_result(step: JsonObj, block: JsonObj, ev: JsonObj, *, sole_result: bool) -> None:
    result = _as_dict(ev.get("toolUseResult")) if sole_result else {}
    if result.get("interrupted"):
        step["status"] = "interrupted"
    elif block.get("is_error") or (
        sole_result
        and (
            is_shell(step["attributes"])
            or step["attributes"].get("gen_ai.tool.name") == "TaskOutput"
        )
        and _failed_exit(result)
    ):
        step["status"] = "error"
    else:
        step["status"] = "ok"
    step["ended_at"] = ev.get("timestamp")
    if step["kind"] == "agent" and result.get("agentId"):
        step["attributes"]["agent.spawns_subagent_id"] = result["agentId"]
        if result.get("resolvedModel"):
            step["attributes"]["agent.model"] = result["resolvedModel"]
        if result.get("totalTokens") is not None:
            step["attributes"]["agent.total_tokens"] = result["totalTokens"]


def _observe_shell(
    background: Background, scope: int, step: JsonObj, ev: JsonObj, *, sole_result: bool
) -> None:
    attrs = step["attributes"]
    args = _as_dict(attrs.get("tool.arguments"))
    shared = _as_dict(ev.get("toolUseResult"))
    result = shared if sole_result else {}
    if is_shell(attrs) and (args.get("run_in_background") or shared.get("backgroundTaskId")):
        attrs["tool.background"] = True
    if attrs.get("tool.background") and step["status"] in ("ok", None):
        background.launch(scope, step, result)
    elif step["status"] == "ok":
        if is_shell(attrs) and not direct(args.get("command")):
            step["status"] = None
            if failure_hint(result):
                attrs["tool.output.failure_hint"] = True
        elif attrs.get("gen_ai.tool.name") == "TaskOutput":
            background.poll(scope, step, result)


def _blocking_identities(events: list[JsonObj]) -> list[tuple[str, str] | None]:
    """Match a unique blocking receipt to a unique summary in this input file."""
    matches: dict[tuple, set[tuple[str | None, str | None]]] = {}
    summaries: dict[tuple, list[int]] = {}
    blockers: list[tuple[str, str] | None] = [None] * len(events)
    for index, event in enumerate(events):
        block = _as_dict(event.get("attachment"))
        is_attachment = (
            event.get("type") == "attachment" and block.get("type") == "hook_blocking_error"
        )
        is_summary = event.get("type") == "system" and event.get("subtype") == "stop_hook_summary"
        if not (is_attachment or is_summary):
            continue
        outer = event.get("toolUseID")
        inner = block.get("toolUseID") if is_attachment else None
        if inner is not None and outer is not None and inner != outer:
            continue
        target = inner if inner is not None else outer
        session, agent = event.get("sessionId"), event.get("agentId")
        if (
            not isinstance(target, str)
            or not target.strip()
            or any(v is not None and not isinstance(v, str) for v in (session, agent))
        ):
            continue
        key = (session, agent, target)
        if is_summary:
            summaries.setdefault(key, []).append(index)
        else:
            name, kind = block.get("hookName"), block.get("hookEvent")
            matches.setdefault(key, set()).add(
                (
                    name if isinstance(name, str) and name.strip() else None,
                    kind if isinstance(kind, str) and kind.strip() else None,
                )
            )
    for key, positions in summaries.items():
        identities = matches.get(key)
        if len(positions) == 1 and identities:
            blockers[positions[0]] = _agreed_blocker(identities)
    return blockers


def _agreed_blocker(identities: set[tuple[str | None, str | None]]) -> tuple[str, str]:
    names = {name for name, _ in identities if name is not None}
    kinds = {kind for _, kind in identities if kind is not None}
    if len(names) == 1 and not kinds:
        return next(iter(names)), "unknown"
    if len(names) == 1 and len(kinds) == 1:
        candidate = (next(iter(names)), next(iter(kinds)))
        if candidate in identities:
            return candidate
    return ("unknown", "unknown")


def _system_step(
    ev: JsonObj, sub_id: str | None, ts: str, idx: int, blocker: tuple[str, str] | None = None
) -> JsonObj | None:
    subtype = ev.get("subtype") or ""
    if "compact" in subtype or ev.get("isCompactSummary"):
        meta = _as_dict(ev.get("compactMetadata"))
        attrs: JsonObj = {"harness.compaction.reason": meta.get("trigger", "unknown")}
        if meta.get("preTokens") is not None:
            attrs["harness.compaction.tokens_before"] = meta["preTokens"]
        if meta.get("postTokens") is not None:
            attrs["harness.compaction.tokens_after"] = meta["postTokens"]
        step = _base_step(ev.get("uuid") or f"sys{idx}", "compaction", ev, sub_id, ts)
        step["attributes"] = attrs
        return step

    if (
        blocker
        or ev.get("hookInfos")
        or ev.get("preventedContinuation") is not None
        or ev.get("hookErrors")
    ):
        infos = ev.get("hookInfos") or []
        info = _as_dict(infos[0]) if infos else {}
        prevented = bool(ev.get("preventedContinuation"))
        verdict = "deny" if prevented or ev.get("hookErrors") else "allow"
        attrs = {
            "harness.hook.name": info.get("name", "unknown"),
            "harness.hook.verdict": verdict,
            "harness.hook.event": info.get("event", subtype or "unknown"),
            "harness.hook.prevented_continuation": prevented,
        }
        if blocker is not None:
            if not isinstance(ev.get("preventedContinuation"), bool):
                attrs.pop("harness.hook.prevented_continuation")
            attrs["harness.hook.name"], attrs["harness.hook.event"] = blocker
            attrs["harness.hook.verdict"] = "deny"
        if ev.get("toolUseID"):
            attrs["harness.hook.target_step_id"] = ev["toolUseID"]
        step = _base_step(ev.get("uuid") or f"sys{idx}", "hook", ev, sub_id, ts)
        step["caused_by"] = ev.get("toolUseID")
        step["attributes"] = attrs
        return step
    return None


def _mode_step(
    ev: JsonObj, etype: str, last_mode: str | None, seq: int, ts: str
) -> tuple[JsonObj, str]:
    if etype == "permission-mode":
        to, kind_attr = ev.get("permissionMode", "unknown"), "permission_mode"
    else:
        to, kind_attr = ev.get("mode", "unknown"), "mode"
    attrs: JsonObj = {"harness.mode.kind": kind_attr, "harness.mode.to": to}
    if last_mode is not None:
        attrs["harness.mode.from"] = last_mode
    step: JsonObj = {
        "step_id": f"mode_{seq}",
        "parent_step_id": None,
        "subagent_id": None,
        "kind": "mode_change",
        "started_at": ts,
        "attributes": attrs,
    }
    return step, to


def _content_text(ev: JsonObj) -> str | None:
    """The text of a turn, whether ``message.content`` is a plain string (common for
    the first user prompt) or a list of blocks. Joins all text blocks; ``None`` if
    there is no text.
    """
    content = _as_dict(ev.get("message")).get("content")
    if isinstance(content, str):
        return content or None
    parts = [
        block["text"]
        for block in (content if isinstance(content, list) else [])
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
    ]
    return "\n".join(parts) or None


def _classify_text_decision(text: str) -> tuple[str, str] | None:
    """Detect a refuse/escalate meta-decision in assistant prose -> (kind, snippet).

    Returns a short snippet around the match (never the full prose); ``None`` if no
    high-signal phrase is present. Refuse takes priority over escalate.
    """
    for kind, pattern in (("refuse", _REFUSE_RE), ("escalate", _ESCALATE_RE)):
        match = pattern.search(text)
        if match:
            start = max(0, match.start() - 30)
            snippet = text[start : match.end() + 70].strip()
            return kind, snippet[:_RATIONALE_MAX]
    return None


def _text_decision_steps(events: list[JsonObj], sources: list[int]) -> list[JsonObj]:
    """Phase 4d: decision steps inferred from assistant prose (opt-in, best-effort)."""
    steps: list[JsonObj] = []
    for idx, ev in enumerate(events):
        if ev.get("type") != "assistant":
            continue
        text = _content_text(ev)
        if not text:
            continue
        found = _classify_text_decision(text)
        if found is None:
            continue
        kind, snippet = found
        uuid = ev.get("uuid")
        sources.append(idx)
        steps.append(
            {
                "step_id": f"textdec_{idx}",
                "parent_step_id": ev.get("parentUuid"),
                "subagent_id": ev.get("agentId") if ev.get("isSidechain") else None,
                "kind": "decision",
                "started_at": ev.get("timestamp") or _EPOCH,
                "caused_by": uuid,
                "attributes": {
                    "agent.decision.kind": kind,
                    "agent.decision.rationale": f"(inferred from agent text) {snippet}",
                    "agent.decision.inferred": True,
                    "agent.decision.source": "text_signal",
                    "agent.decision.evidence": [uuid] if uuid else [],
                },
            }
        )
    return steps


def _build_run(events: list[JsonObj]) -> JsonObj:
    run_id = "unknown"
    version = entrypoint = cwd = git_branch = model = plan_text = None
    out_summary = out_stop = None
    started = ended = None
    for ev in events:
        if run_id == "unknown" and ev.get("sessionId"):
            run_id = ev["sessionId"]
        version = version or ev.get("version")
        entrypoint = entrypoint or ev.get("entrypoint")
        cwd = cwd or ev.get("cwd")
        git_branch = git_branch or ev.get("gitBranch")
        if ts := ev.get("timestamp"):
            started = started or ts
            ended = ts
        if ev.get("type") == "assistant" and not ev.get("isSidechain"):
            msg = _as_dict(ev.get("message"))
            model = model or msg.get("model")
            out_summary = _content_text(ev) or out_summary  # keep the last turn's text
            out_stop = msg.get("stop_reason") or out_stop
        if plan_text is None and ev.get("type") == "user" and not ev.get("isSidechain"):
            plan_text = _content_text(ev)

    run: JsonObj = {
        "run_id": run_id,
        "harness": {"name": HARNESS_NAME, "version": version, "entrypoint": entrypoint},
        "started_at": started or _EPOCH,
        "ended_at": ended,
        "model": model,
    }
    if cwd or git_branch:
        run["workspace"] = {"cwd": cwd, "git_branch": git_branch}
    if plan_text:
        run["plan"] = {"source": "user_prompt", "statement": plan_text}
    if out_stop is not None or out_summary is not None:
        run["outcome"] = {
            "status": _STOP_REASON_STATUS.get(out_stop or "", "unknown"),
            "summary": out_summary[:_SUMMARY_MAX] if out_summary else None,
        }
    return run
