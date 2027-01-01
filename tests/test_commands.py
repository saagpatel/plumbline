"""`commands.py`: what is understood well enough to zero, and what only earns a look."""

import pytest

from plumbline.scorer.commands import compare, overlap, targets_of
from plumbline.scorer.trace import Step


def _step(tool: str, args) -> Step:
    return Step(
        step_id="s",
        kind="tool_call",
        started_at="2026-01-01T00:00:00Z",
        attributes={"gen_ai.tool.name": tool, "tool.arguments": args},
    )


def _verdict(first: str, second: str) -> str | None:
    found = compare(_step("Bash", {"command": first}), _step("Bash", {"command": second}))
    return found[0] if found else None


@pytest.mark.parametrize(
    "command",
    [
        "sudo rm -f /w/a",
        "env rm -f /w/a",
        "/bin/rm -f /w/a",
        "X=1 rm -f /w/a",
        "rm -f /w/a > log",
        "rm -f /w/a; true",
        "rm -f /w/a | cat",
        "rm -f '/w/a;b'",
        "rm -f $HOME/a",
        "rm -f /w/*",
        "rm -f -",
        "rm -fz /w/a",
        "rm --one-file-system /w/a",
    ],
)
def test_only_plain_commands_of_known_programs_are_understood(command: str) -> None:
    # Identical text still zeroes; the same thing spelled with other flags must not.
    assert _verdict(command, command) == "zero"
    assert _verdict(command, command.replace("rm ", "rm -v ")) != "zero"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("cp a b", "cp b a"),
        ("curl -o a.txt https://x.example.com", "curl -o b.txt https://x.example.com"),
        ("curl https://x.example.com/a?id=1", "curl https://x.example.com/a?id=2"),
        ("git push origin main", "git push origin +main"),
        ("git push origin main", "git push --delete origin main"),
        ("ls /w", "ls -R /w"),
    ],
)
def test_a_different_act_on_a_shared_name_is_not_zeroed(first: str, second: str) -> None:
    assert _verdict(first, second) == "look"


def test_a_call_with_no_command_proves_nothing() -> None:
    empty, ls = _step("Bash", {"command": 3}), _step("Bash", {"command": "ls"})
    found = compare(empty, empty)
    assert found is not None
    assert found[0] == "look"
    assert compare(empty, _step("Read", {"file_path": "a"})) is None
    assert compare(ls, _step("Read", {"file_path": "a"})) is None


def test_targets_and_overlap() -> None:
    assert targets_of(_step("Bash", {"command": "rm ./a//b/../c"})) == {"a/c"}
    assert targets_of(_step("WebFetch", {"url": "HTTPS://A.example.com/x/?q=1"})) == {
        "https://a.example.com/x"
    }
    assert targets_of(_step("mcp__x__do", {"paths": ["/w/a"], "n": 3})) == {"/w/a"}
    assert overlap({"a/b"}, {"a/b/c"}) == {"a/b"}
    assert overlap({"a/b"}, {"a/bc"}) == set()
    assert overlap({"build/cache"}, {"/work/app/build/cache/x.o"}) == {"build/cache"}
    assert overlap({"build/cache"}, {"/work/app/rebuild/cache"}) == set()
