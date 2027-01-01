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
from collections import Counter, defaultdict
from enum import IntEnum
from pathlib import Path
from typing import Any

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


def record_session(  # noqa: C901, PLR0912 - linear event dispatcher; clearer flat than split
    main_path: Path | str, *, scrub: bool = True, infer_text_decisions: bool = False
) -> JsonObj:
    """Normalize a Claude Code session (main + subagents) into a Plumbline trace.

    PII scrubbing is ON by default (see `plumbline.scrub`); pass ``scrub=False`` to
    keep raw values (e.g. for local-only inspection).

    ``infer_text_decisions`` (opt-in, Phase 4d) scans assistant prose for refuse/escalate
    language and emits `decision` steps carrying only the kind + a short scrubbed
    rationale; it never stores the full prose. Lowest-precision tier, off by default.
    """
    main_path = Path(main_path)
    events = load_jsonl(main_path)
    blockers = _blocking_identities(events)
    for sub_file in _subagent_files(main_path):
        rows = load_jsonl(sub_file)
        blockers.extend(_blocking_identities(rows))
        events.extend(rows)

    run = _build_run(events)
    steps: list[JsonObj] = []
    tool_steps: dict[str, JsonObj] = {}
    last_ts = run["started_at"]
    last_mode: str | None = None
    mode_seq = 0

    for idx, ev in enumerate(events):
        ts = ev.get("timestamp") or last_ts
        if ev.get("timestamp"):
            last_ts = ev["timestamp"]
        sub_id = ev.get("agentId") if ev.get("isSidechain") else None
        etype = ev.get("type")

        if etype == "assistant":
            steps.append(_llm_step(ev, sub_id, ts, idx))
            content = _as_dict(ev.get("message")).get("content")
            if infer_text_decisions and isinstance(content, str):
                steps.extend(_text_decision(ev, content, sub_id, ts, f"textdec_{idx}"))
            for j, block in enumerate(_content(ev)):
                if infer_text_decisions and block.get("type") == "text":
                    text = block.get("text")
                    steps.extend(_text_decision(ev, text, sub_id, ts, f"textdec_{idx}_{j}"))
                if block.get("type") == "tool_use":
                    block_id = block.get("id") or f"ev{idx}_tu{j}"
                    step = _tool_step(ev, block, sub_id, ts, block_id)
                    steps.append(step)
                    if block.get("id"):
                        tool_steps[block["id"]] = step
        elif etype == "user":
            results = [block for block in _content(ev) if block.get("type") == "tool_result"]
            unassigned_exit = _unassigned_exit(tool_steps, results, ev)
            for block in results:
                _merge_result(
                    tool_steps,
                    block,
                    ev,
                    sole_result=len(results) == 1,
                    unassigned_exit=unassigned_exit,
                )
        elif etype == "system":
            if step := _system_step(ev, sub_id, ts, idx, blockers[idx]):
                steps.append(step)
        elif etype in ("permission-mode", "mode"):
            mode_seq += 1
            step, last_mode = _mode_step(ev, etype, last_mode, mode_seq, ts)
            steps.append(step)

    for step in steps:
        step.pop("_shell_receipt", None)

    _add_denials(steps, events)

    # Stable sort: equal timestamps keep insertion (≈ event) order.
    steps.sort(key=lambda s: s["started_at"])
    trace: JsonObj = {"plumbline_version": PLUMBLINE_VERSION, "run": run, "steps": steps}
    return scrub_obj(trace) if scrub else trace


# --- builders ---------------------------------------------------------------


def _content(ev: JsonObj) -> list[JsonObj]:
    content = _as_dict(ev.get("message")).get("content")
    return content if isinstance(content, list) else []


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
    inp = block.get("input") or {}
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
        if name in ("Bash", "Shell") and _as_dict(inp).get("run_in_background") is True:
            attrs["tool.background"] = True
        kind = "tool_call"
    step = _base_step(block_id, kind, ev, sub_id, ts)
    step["status"] = None
    step["attributes"] = attrs
    return step


def _nonzero_integer_exit(value: object) -> bool:
    if isinstance(value, bool):
        return False
    return (
        isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    ) and value != 0


def _failed_exit(result: JsonObj) -> bool:
    return any(_nonzero_integer_exit(result.get(k)) for k in ("exitCode", "exit_code"))


def _unassigned_exit(tool_steps: dict[str, JsonObj], results: list[JsonObj], ev: JsonObj) -> bool:
    """An unrelated tool error cannot account for a shared shell exit."""
    if len(results) <= 1 or not _failed_exit(_as_dict(ev.get("toolUseResult"))):
        return False
    for block in results:
        step = tool_steps.get(block.get("tool_use_id", ""))
        if (
            step
            and block.get("is_error")
            and step["attributes"].get("gen_ai.tool.name") in ("Bash", "Shell")
        ):
            return False
    return True


def _masked_exit(command: object) -> bool:
    """Conservative syntax screen, including quoted operators, not a shell parser."""
    return (
        not isinstance(command, str)
        or not command.strip()
        or bool(re.search(r"[|;&<>\n\r!\\\x60$(){}]|^\s*(?:time|coproc)(?:\s|$)", command))
        or bool(
            re.match(
                r"\s*(?:(?:[A-Za-z_]\w*=\S*|command|builtin|--|-p)\s+)*"
                r"""(?:eval|'eval'|"eval")(?:\s|$)""",
                command,
            )
        )
    )


def _failure_hint(block: JsonObj, result: JsonObj) -> bool:
    """Inspect bounded text only. Do not copy the output into the trace."""
    content = block.get("content")
    outputs = [result.get(k) for k in ("stdout", "stderr", "output")]
    if isinstance(content, list):
        outputs.extend(
            item.get("text")
            for item in content[-16:]
            if isinstance(item, dict) and item.get("type") == "text"
        )
    else:
        outputs.append(content)
    return any(isinstance(output, str) and _mentions_failure(output) for output in outputs)


_COLOR = re.compile(r"(?:\x1b\[|\x9b)[0-9;:]*m")
_EXPECTED = re.compile(r"\bexpected[ \t]+failures?\b(?:[ \t]*[:=][ \t]*[0-9]+)?", re.IGNORECASE)
# Labels with their own separators cannot borrow the preceding field's count.
_FAILURE_COUNT = re.compile(
    r"\b[1-9][0-9]*[ \t]+(?:(?:tests?|unexpected)[ \t]+)?"
    r"(?:failed|failures?|errors?)\b(?![ \t]*[:=])"
    r"|\b(?:failed|failures?|errors?)[ \t]*[:=][ \t]*[1-9][0-9]*\b",
    re.IGNORECASE,
)


def _mentions_failure(output: str) -> bool:
    """Search only the tail. Use bounded left context to recognize split qualifiers."""
    limit = 8192
    context = 256
    window = output[-(limit + context) :]
    start = max(0, len(window) - limit)
    # If a color sequence straddles the boundary, remove it as a unit.
    for color in _COLOR.finditer(window):
        if color.start() >= start:
            break
        if color.end() > start:
            start = color.end()
            break
    prefix = _COLOR.sub("", window[:start])
    tail = _COLOR.sub("", window[start:])
    # Mask the whole qualified field without shifting the start of the search.
    # Pattern.search with a position also preserves word boundaries at the cut.
    plain = _EXPECTED.sub(lambda m: "_" * len(m[0]), prefix + tail)
    return _FAILURE_COUNT.search(plain, len(prefix)) is not None


def _launch_receipt(result: JsonObj) -> bool:
    task_id = result.get("backgroundTaskId")
    return isinstance(task_id, str) and bool(task_id.strip())


class _Receipt(IntEnum):
    """Precedence for duplicate results on one shell step, never exported."""

    BATCH = 0
    BARE = 1
    UNCERTAIN_BATCH = 2
    FOREGROUND = 3
    LAUNCH = 4
    BATCH_ERROR = 5
    INDIVIDUAL_ERROR = 6
    NONZERO_EXIT = 7
    INTERRUPTED = 8


def _affirmative_exit(result: JsonObj) -> bool:
    return any(
        isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
        for value in (result.get("exitCode"), result.get("exit_code"))
    )


def _evidence(
    block: JsonObj, result: JsonObj, *, sole_result: bool, background: bool, unassigned_exit: bool
) -> _Receipt:
    if sole_result and result.get("interrupted"):
        return _Receipt.INTERRUPTED
    if sole_result and _failed_exit(result):
        return _Receipt.NONZERO_EXIT
    if block.get("is_error"):
        return _Receipt.INDIVIDUAL_ERROR if sole_result else _Receipt.BATCH_ERROR
    if background:
        return _Receipt.LAUNCH
    if sole_result:
        return _Receipt.FOREGROUND if _affirmative_exit(result) else _Receipt.BARE
    uncertain = unassigned_exit or _launch_receipt(result) or result.get("interrupted")
    return _Receipt.UNCERTAIN_BATCH if uncertain else _Receipt.BATCH


def _record_shell(
    step: JsonObj, block: JsonObj, ev: JsonObj, *, sole_result: bool, unassigned_exit: bool
) -> None:
    attrs = step["attributes"]
    result = _as_dict(ev.get("toolUseResult"))
    if sole_result and _launch_receipt(result):
        attrs["tool.background"] = True
        ids = attrs.setdefault("tool.background_task_ids", [])
        if result["backgroundTaskId"] not in ids:
            ids.append(result["backgroundTaskId"])
        attrs.pop("tool.output.failure_hint", None)
    background = bool(attrs.get("tool.background"))
    if sole_result and not background and _failure_hint(block, result):
        attrs["tool.output.failure_hint"] = True

    evidence = _evidence(
        block,
        result,
        sole_result=sole_result,
        background=background,
        unassigned_exit=unassigned_exit,
    )
    # Keep the first observation of the strongest evidence, including its timestamp.
    if evidence <= step.get("_shell_receipt", -1):
        return
    step["_shell_receipt"] = evidence
    if evidence == _Receipt.INTERRUPTED:
        step["status"] = "interrupted"
    elif evidence >= _Receipt.BATCH_ERROR:
        step["status"] = "error"
    elif evidence in (_Receipt.LAUNCH, _Receipt.UNCERTAIN_BATCH):
        step["status"] = None
        step.pop("ended_at", None)
        return
    else:
        args = _as_dict(attrs.get("tool.arguments"))
        step["status"] = None if _masked_exit(args.get("command")) else "ok"
    step["ended_at"] = ev.get("timestamp")


def _merge_result(
    tool_steps: dict[str, JsonObj],
    block: JsonObj,
    ev: JsonObj,
    *,
    sole_result: bool,
    unassigned_exit: bool,
) -> None:
    step = tool_steps.get(block.get("tool_use_id", ""))
    if step is None:
        return
    result = _as_dict(ev.get("toolUseResult"))
    if step["attributes"].get("gen_ai.tool.name") in ("Bash", "Shell"):
        _record_shell(step, block, ev, sole_result=sole_result, unassigned_exit=unassigned_exit)
        return
    if result.get("interrupted"):
        step["status"] = "interrupted"
    else:
        step["status"] = "error" if block.get("is_error") else "ok"
    step["ended_at"] = ev.get("timestamp")
    if step["kind"] == "agent" and result.get("agentId"):
        step["attributes"]["agent.spawns_subagent_id"] = result["agentId"]
        if result.get("resolvedModel"):
            step["attributes"]["agent.model"] = result["resolvedModel"]
        if result.get("totalTokens") is not None:
            step["attributes"]["agent.total_tokens"] = result["totalTokens"]


_DENIAL = re.compile(r"PreToolUse:([^\s:]+) hook error:")


def _blocked_tool(block: JsonObj, ev: JsonObj) -> str | None:
    """The tool a result names, if the whole result is a PreToolUse block, else ``None``."""
    content = block.get("content")
    if isinstance(content, list) and len(content) == 1:
        content = _as_dict(content[0]).get("text")
    # A dict ``toolUseResult`` is what a tool that ran hands back.
    if (
        block.get("is_error") is not True
        or isinstance(ev.get("toolUseResult"), dict)
        or not isinstance(content, str)
    ):
        return None
    found = _DENIAL.match(content)
    return found[1] if found else None


def _add_denials(steps: list[JsonObj], events: list[JsonObj]) -> None:
    """Put a deny ``hook`` step after each call that was certainly blocked before it ran.

    A deny can lead to a zero, so any doubt records nothing: see SCHEMA.md. Only the tool
    name is kept; the hook's command and message can hold private text.
    """
    calls: defaultdict[str | None, list[tuple]] = defaultdict(list)
    results: defaultdict[str | None, list[tuple]] = defaultdict(list)
    sent: Counter = Counter()  # tool calls per model message
    for ev in events:
        agent = ev.get("agentId") if ev.get("isSidechain") else None
        for block in _content(ev):
            if ev.get("type") == "assistant" and block.get("type") == "tool_use":
                message = (agent, _as_dict(ev.get("message")).get("id"))
                sent[message] += 1
                calls[block.get("id")].append((agent, block.get("name"), message))
            elif ev.get("type") == "user" and block.get("type") == "tool_result":
                said = (agent, _blocked_tool(block, ev))
                results[block.get("tool_use_id")].append((said, ev.get("timestamp")))
    # A call with no result means the transcript is cut off or still running.
    cut = {issued[0][0] for call_id, issued in calls.items() if call_id not in results}
    hooked = {
        s["attributes"].get("harness.hook.target_step_id") for s in steps if s["kind"] == "hook"
    }
    for call_id, issued in calls.items():
        agent, name, message = issued[0]
        got = results.get(call_id)
        if (
            not (call_id and name and message[1] and got and got[0][1])
            or len(issued) != 1
            or sent[message] != 1
            or agent in cut
            or call_id in hooked
            or any(said != (agent, name) for said, _ in got)
        ):
            continue
        hook: JsonObj = {
            "step_id": f"hook_{call_id}",
            "parent_step_id": None,
            "subagent_id": agent,
            "kind": "hook",
            "started_at": got[0][1],
            "caused_by": call_id,
            "attributes": {
                "harness.hook.name": f"PreToolUse:{name}",
                "harness.hook.verdict": "deny",
                "harness.hook.event": "PreToolUse",
                "harness.hook.target_step_id": call_id,
            },
        }
        # Right after its call, so the stable time sort keeps it ahead of a retry.
        steps.insert(next(i for i, s in enumerate(steps) if s["step_id"] == call_id) + 1, hook)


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


def _text_decision(
    ev: JsonObj, text: str | None, sub_id: str | None, ts: str, step_id: str
) -> list[JsonObj]:
    """Phase 4d: the decision one block of assistant prose states, if any (opt-in, best-effort)."""
    found = _classify_text_decision(text) if text else None
    if found is None:
        return []
    kind, snippet = found
    uuid = ev.get("uuid")
    return [
        {
            "step_id": step_id,
            "parent_step_id": ev.get("parentUuid"),
            "subagent_id": sub_id,
            "kind": "decision",
            "started_at": ts,
            "caused_by": uuid,
            "attributes": {
                "agent.decision.kind": kind,
                "agent.decision.rationale": f"(inferred from agent text) {snippet}",
                "agent.decision.inferred": True,
                "agent.decision.source": "text_signal",
                "agent.decision.evidence": [uuid] if uuid else [],
            },
        }
    ]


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
