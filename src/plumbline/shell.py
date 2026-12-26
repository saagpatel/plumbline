"""Conservative shell evidence shared by recording and structural inference."""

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
    return bool(_FILTER.fullmatch(command.strip())) or not re.search(
        r"[|;&!(){}\x60]|\b(?:eval|coproc)\b", command
    )


def redacted(value: object) -> bool:
    """Scrub replacements can conceal both identity and shell operators."""
    return isinstance(value, str) and any(
        marker in value for marker in ("<email>", "<token>", "<hex>", "~")
    )


def execution_args(args: Mapping[str, object]) -> dict[str, object]:
    """Keep execution options such as environment, directory and shell."""
    return {
        k: v for k, v in args.items() if k not in ("description", "timeout", "run_in_background")
    }


def direct_evidence(attrs: Mapping[str, object], command: object) -> bool:
    if not isinstance(command, str) or not command.strip():
        return False
    # New traces classify the input before scrubbing can swallow operators.
    # Visible compound syntax still overrides an inconsistent imported flag.
    if "tool.command.direct" in attrs:
        return attrs["tool.command.direct"] is True and direct(command)
    return not redacted(command) and direct(command)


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
