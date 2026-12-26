"""Conservative shell evidence for the Claude Code recorder."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

# Only exempt a quoted pattern at a known filter position. Quoted shell scripts
# and execution wrappers can still hide a pipeline inside a single argument.
_FILTER = re.compile(r"""(?:pytest\s+-k|go\s+test\s+-run)\s+(['"])[\w.^$| -]+\1(?:\s+[\w./~-]+)*""")


def direct(command: object) -> bool:
    """Could the shell result be used as evidence about a single operation?"""
    if not isinstance(command, str) or not command.strip() or "\n" in command:
        return False
    if asynchronous(command):
        return False
    return bool(_FILTER.fullmatch(command.strip())) or not re.search(
        r"[|;&!(){}$\x60]|\beval\b|\b(?:[bdkz]?ash|[zkc]?sh|fish)\b.*\s-[a-zA-Z]*c",
        command,
    )


def is_shell(attrs: Mapping[str, object]) -> bool:
    return attrs.get("gen_ai.tool.name") in ("Bash", "Shell") or attrs.get("tool.result.kind") in (
        "bash",
        "shell",
    )


def mentions_failure(output: object) -> bool:
    """A bounded warning about visible text, never a verdict or an exported excerpt."""
    return isinstance(output, str) and bool(
        re.search(r"\b[1-9][0-9]*\s+(?:failed|errors?)\b", output[-8192:], re.IGNORECASE)
    )


# Skip quotes, escapes, comments and redirections before testing a bare &.
# This recognizes top-level shell syntax, not the contents of nested scripts.
_TOKENS = re.compile(
    r"""\\[\s\S]|'[^']*'|"(?:[^"\\]|\\[\s\S])*"|(?<!\S)#[^\n]*|&&|&>>?|[<>|;]&|(?P<job>&)"""
)


# Bash allows time, time -p and negation as pipeline prefixes. Only a
# reserved word in command position opens a coprocess.
_COPROC = re.compile(
    r"(?:^|[;&|()\n])\s*(?:(?:time|!|-p|--|if|then|elif|else|do|while|until|\{)\s+)*coproc(?=$|[\s;&|()])"
)


def asynchronous(command: object) -> bool:
    if not isinstance(command, str):
        return False
    # Retain separator tokens, mask quoted arguments, escaped characters and
    # comments. A word used as a search term is not a command.
    masked = _TOKENS.sub(lambda m: m[0] if m[0] in {"&&", "|&", ";&", "&"} else "_", command)
    return bool(_COPROC.search(masked)) or any(
        m.lastgroup == "job" for m in _TOKENS.finditer(command)
    )


def failure_hint(*records: Mapping[str, object]) -> bool:
    return any(
        mentions_failure(row.get(k)) for row in records for k in ("output", "stdout", "stderr")
    )
