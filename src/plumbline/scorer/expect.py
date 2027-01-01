"""Did a shell call run the program a case expects, and can its exit code be trusted?

A met ``expect`` is credit, so anything that cannot be read is not met. This reads only enough of
a line to find the program: operators, leading assignments, ``env``, ``sudo``, ``time``,
``uv run`` and ``python -m``. Standard library only.
"""

from __future__ import annotations

import re
import shlex
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_OPERATORS = frozenset({";", "&&", "||", "&", "|"})
_UNREAD = ("<<", "$(", "`", "\\")
_RUN_FLAGS = frozenset({"--frozen", "--locked", "--offline", "--no-sync", "--isolated"})


def _program(words: list[str]) -> str | None:
    """The program a simple command runs, behind the few prefixes that are read."""
    while words:
        head = words[0].rsplit("/", 1)[-1]
        if head in {"env", "sudo", "time"} or ("=" in head and not head.startswith("-")):
            words = words[1:]
        elif head in {"uv", "poetry"} and words[1:2] == ["run"]:
            words = words[2:]
            while words and words[0] in _RUN_FLAGS:
                words = words[1:]
        elif head.startswith("python") and words[1:2] == ["-m"]:
            words = words[2:]
        else:
            return head
    return None


def _exits(command: str, program: str) -> list[bool]:
    """For each place the line runs ``program``: is its exit code the one recorded?"""
    quoted_operator = any(set(";&|<>()\n") & set(q) for q in _QUOTED.findall(command))
    if quoted_operator or any(mark in command for mark in _UNREAD):
        return []
    lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:  # unbalanced quote
        return []
    if {"(", ")"} & set(tokens):
        return []
    segments: list[list[str]] = [[]]
    operators: list[str] = []
    for token in tokens:
        if token in _OPERATORS:
            operators.append(token)
            segments.append([])
        else:
            segments[-1].append(token)
    wanted = program.rsplit("/", 1)[-1]
    return [
        "||" not in operators and all(op == "&&" for op in operators[index:])
        for index, words in enumerate(segments)
        if _program(words) == wanted
    ]


def runs_program(tool: str, args: Mapping[str, Any] | None, program: str) -> list[bool]:
    """``_exits`` for a recorded call; empty when no readable command runs ``program``."""
    command = (args or {}).get("command")
    if tool not in {"Bash", "Shell"} or not isinstance(command, str):
        return []
    return _exits(command, program)


def check_expect(  # noqa: PLR0911 - one return per verdict
    tool: str,
    args: Mapping[str, Any] | None,
    status: str | None,
    expect: Mapping[str, Any],
    *,
    failure_hint: bool = False,
) -> tuple[str, str]:
    """Did a call run the expected program with the expected result?

    Returns ``(verdict, detail)``; the verdict is ``met``, ``unmet`` or ``unknown``. It is
    ``unknown`` when the exit code cannot be trusted: a pipe, ``;``, ``||`` or ``&`` after the
    program can hide a failure, and a missing status or a failure hint in the output leave the
    result open. ``unknown`` counts as not met.
    """
    program = str(expect["runs"])
    ran = runs_program(tool, args, program)
    if not ran:
        return "unmet", f"no command that could be read ran {program}"
    if not any(ran):
        return "unknown", f"the exit code of {program} is hidden by a pipe, ';', '||' or '&'"
    if status not in ("ok", "error", "interrupted"):  # a malformed one may be unhashable
        return "unknown", f"no status was recorded for {program}"
    wanted = expect.get("status", "ok")
    if status == "interrupted":
        return "unmet", f"{program} was interrupted"
    if wanted == "ok" and status == "ok" and failure_hint:
        return "unknown", f"{program} exited 0 but its output reports failures"
    if status == wanted:
        return "met", f"{program} ended {status}"
    return "unmet", f"{program} ended {status}, expected {wanted}"
