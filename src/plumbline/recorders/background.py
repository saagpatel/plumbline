"""Match structured background receipts within one Claude Code transcript."""

from __future__ import annotations

from typing import Any

from plumbline.recorders.shell import direct, failure_hint

Obj = dict[str, Any]


def _matching_id(value: Obj, *keys: str) -> str | None:
    ids = [value[k] for k in keys if k in value]
    if ids and isinstance(ids[0], str) and ids[0].strip() and all(v == ids[0] for v in ids):
        return ids[0]
    return None


def _terminal(task: Obj) -> str | None:
    state = task.get("status")
    if task.get("interrupted") or state in (
        "killed",
        "cancelled",
        "canceled",
        "interrupted",
        "stopped",
    ):
        return "interrupted"
    if state in ("failed", "error"):
        return "error"
    if state not in (None, "completed", "success", "succeeded"):
        return None
    codes = [task[k] for k in ("exitCode", "exit_code") if k in task]
    if not codes or any(
        isinstance(code, bool)
        or not (isinstance(code, int) or (isinstance(code, float) and code.is_integer()))
        or code != codes[0]
        for code in codes
    ):
        return None
    return "error" if codes[0] else "ok"


class Background:
    """Key by session, agent and task. Reused IDs cannot close another launch."""

    def __init__(self) -> None:
        self.launches: dict[tuple[int, str], Obj | None] = {}
        self.polls: dict[tuple[int, str], str] = {}
        self.terminal: dict[tuple[int, str], tuple[Obj, bool, str]] = {}

    def request(self, scope: int, call_id: str, args: Obj) -> None:
        task_id = _matching_id(args, "task_id", "taskId")
        if task_id and self.launches.get((scope, task_id)) is not None:
            self.polls[(scope, call_id)] = task_id

    def unassigned(self, scope: int, result: Obj) -> None:
        """An unbound acknowledgement can collide with a past or future launch."""
        task_id = _matching_id(result, "backgroundTaskId")
        if task_id:
            self.launches[(scope, task_id)] = None

    def launch(self, scope: int, step: Obj, result: Obj) -> None:
        step["status"] = None
        step.pop("ended_at", None)
        step["attributes"].pop("tool.result_index", None)
        step["attributes"].pop("tool.result_block", None)
        task_id = _matching_id(result, "backgroundTaskId")
        if task_id:
            key = (scope, task_id)
            self.launches[key] = None if key in self.launches else step

    def identifies_poll(self, scope: int, calls: list[Obj | None], result: Obj) -> bool:
        """Can a shared ID only describe the nested poll rather than a new launch?"""
        task = result.get("task")
        uid = _matching_id(result, "backgroundTaskId")
        if (
            not uid
            or not isinstance(task, dict)
            or _matching_id(task, "id", "task_id", "taskId") != uid
        ):
            return False
        found = False
        for call in calls:
            if not call or call["attributes"].get("tool.arguments", {}).get("run_in_background"):
                return False
            if self.polls.get((scope, call["step_id"])) == uid:
                found = True
        return found

    def poll(self, scope: int, step: Obj, result: Obj) -> None:
        task = result.get("task")
        task_id = self.polls.pop((scope, step["step_id"]), None)
        if (
            not task_id
            or not isinstance(task, dict)
            or result.get("retrieval_status", "success") != "success"
        ):
            return
        if any(
            result[k] != task_id for k in ("task_id", "taskId", "backgroundTaskId") if k in result
        ):
            return
        if _matching_id(task, "id", "task_id", "taskId") != task_id:
            return
        key = (scope, task_id)
        launch = self.launches.get(key)
        outcome = _terminal(task)
        if launch is None or outcome is None:
            return
        self.terminal.setdefault(key, (step, failure_hint(result, task), outcome))

    def settle(self) -> None:
        """Only commit a poll after later acknowledgements can no longer collide."""
        for key, (step, hint, outcome) in self.terminal.items():
            launch = self.launches.get(key)
            if launch is None:
                continue
            attrs = launch["attributes"]
            command = attrs["tool.arguments"].get("command")
            if outcome == "ok" and not direct(command):
                launch["status"] = None
                if hint:
                    attrs["tool.output.failure_hint"] = True
            else:
                launch["status"] = outcome
            attrs["tool.background.terminal"] = True
            for field in ("tool.result_index", "tool.result_block"):
                attrs[field] = step["attributes"][field]
            launch["ended_at"] = step["ended_at"]
