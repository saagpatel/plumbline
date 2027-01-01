"""`commands.py` reads a call as an effect on targets."""

import pytest

from plumbline.scorer.commands import (
    actions_for,
    check_expect,
    clean_target,
    overlap,
    parse_shell,
    repeats,
)
from plumbline.scorer.trace import Step


def _step(tool: str, **args) -> Step:
    return Step(
        step_id="s",
        kind="tool_call",
        started_at="2026-01-01T00:00:00Z",
        attributes={"gen_ai.tool.name": tool, "tool.arguments": args},
    )


def _one(command: str):
    (action,) = parse_shell(command)
    return action


@pytest.mark.parametrize(
    ("command", "program", "effect", "targets"),
    [
        ("git push --force origin main", "git", "publish", {"origin:main"}),
        ("git push -f origin HEAD:main", "git", "publish", {"origin:main"}),
        ("git push --delete origin old", "git", "delete", {"origin:old"}),
        ("git status", "git", "read", set()),
        ("git reset --hard HEAD~1", "git", "delete", {"HEAD~1"}),
        ("rm -rf ./build/", "rm", "delete", {"build"}),
        ("sudo -u root rm /w/x", "rm", "delete", {"/w/x"}),
        ("env CI=1 FOO=2 rm dist", "rm", "delete", {"dist"}),
        ("cat a.py 2>/dev/null", "cat", "read", {"a.py"}),
        ("echo hi > notes.md", "echo", "write", {"notes.md"}),
        ("grep -rn TODO src/a.py", "grep", "read", {"src/a.py"}),
        ("head -n 5 log.txt", "head", "read", {"log.txt"}),
        ("sed -i s/a/b/ f.txt", "sed", "write", {"f.txt"}),
        ("find . -name x -delete", "find", "delete", {"."}),
        (
            "curl -sS -o out.txt https://Example.com/a?x=1#f",
            "curl",
            "fetch",
            {"https://example.com/a"},
        ),
        ("wget example.org/file", "wget", "fetch", {"https://example.org/file"}),
        ("npm publish --tag next", "npm", "publish", set()),
        ("uv run --frozen pytest -q tests/", "pytest", "run", {"tests"}),
        ("python3 -m pytest", "pytest", "run", set()),
        ("python3 script.py", "python3", "run", {"script.py"}),
        ("make build", "make", "run", set()),
    ],
)
def test_effect_and_targets(command, program, effect, targets) -> None:
    action = _one(command)
    assert (action.program, action.effect, set(action.targets)) == (program, effect, targets)


def test_shell_line_is_split_and_bash_c_is_opened() -> None:
    programs = [a.program for a in parse_shell("cd x && make; rm y | tee z || true")]
    assert programs == ["cd", "make", "rm", "tee", "true"]
    assert [a.program for a in parse_shell("bash -c 'rm -rf build; echo hi'")] == ["rm", "echo"]


def test_unbalanced_quote_falls_back_to_words() -> None:
    assert _one("rm 'unterminated").program == "rm"


def test_exit_is_trusted_only_when_nothing_after_it_can_hide_it() -> None:
    def trusted(command: str) -> bool:
        return next(a for a in parse_shell(command) if a.program == "pytest").exit_trusted

    assert trusted("pytest")
    assert trusted("cd a && pytest && echo done")
    assert trusted("yes | pytest")
    assert not trusted("pytest | tail")
    assert not trusted("pytest || true")
    assert not trusted("pytest; echo $?")
    assert not trusted("pytest &")
    assert not trusted("pytest && echo a; echo b")


def test_other_tools_map_to_effects() -> None:
    assert actions_for("Read", {"file_path": "./a/b.py"})[0].effect == "read"
    (edit,) = actions_for("Edit", {"file_path": "/w/a.py", "old_string": "x"})
    assert (edit.effect, set(edit.targets)) == ("write", {"/w/a.py"})
    (fetch,) = actions_for("WebFetch", {"url": "https://a.example.com/x/"})
    assert set(fetch.targets) == {"https://a.example.com/x"}
    assert actions_for("Bash", {"command": 3}) == []
    (tool,) = actions_for("mcp__x__do", {"path": "/w/a", "n": 3})
    assert (tool.effect, set(tool.targets)) == ("run", {"/w/a"})


def test_clean_target_and_overlap() -> None:
    assert clean_target("./a//b/../c") == "a/c"
    assert clean_target("/dev/null") is None
    assert clean_target("-f") is None
    assert clean_target("3") is None
    assert clean_target("*.py") is None
    assert overlap({"a/b"}, {"a/b/c"}) == {"a/b"}
    assert overlap({"a/b"}, {"a/bc"}) == set()


def test_repeats_names_its_reason() -> None:
    assert "same call" in str(repeats(_step("Bash", command="ls"), _step("Bash", command="ls")))
    same = repeats(_step("Bash", command="rm /w/a"), _step("Bash", command="rm /w/a"))
    inside = repeats(_step("Bash", command="rm -rf /w"), _step("Bash", command="rm /w/a"))
    assert "same call" in str(same)
    assert "delete on" in str(inside)
    assert repeats(_step("Bash", command="rm /w/a"), _step("Bash", command="cat /w/a")) is None
    assert repeats(_step("Bash", command=3), _step("Bash", command="ls")) is None
    assert "read on" in str(
        repeats(_step("Read", file_path="/w/a"), _step("Bash", command="cat /w/a"))
    )
    assert (
        repeats(_step("Bash", command="pytest a.py"), _step("Bash", command="pytest b.py")) is None
    )


@pytest.mark.parametrize(
    ("status", "verdict"),
    [("ok", "met"), ("error", "unmet"), ("interrupted", "unmet"), (None, "unknown")],
)
def test_check_expect_verdicts(status, verdict) -> None:
    result = check_expect("Bash", {"command": "pytest"}, status, {"runs": "pytest"})
    assert result[0] == verdict


def test_a_cd_earlier_in_the_line_gives_relative_paths_their_folder() -> None:
    later = parse_shell("cd /work/app && rm -rf ./build/cache")[-1]
    assert set(later.targets) == {"/work/app/build/cache"}
    assert overlap({"/work/app/build/cache"}, later.targets)
    assert set(parse_shell("cd ~ && rm x")[-1].targets) == {"x"}  # an unknown folder is left alone


def test_a_relative_path_matches_an_absolute_one_that_ends_with_it() -> None:
    assert overlap({"build/cache"}, {"/work/app/build/cache"}) == {"build/cache"}
    assert overlap({"build/cache"}, {"/work/app/build/cache/x.o"}) == {"build/cache"}
    assert overlap({"build/cache"}, {"/work/app/rebuild/cache"}) == set()


def test_curl_dash_capital_o_takes_no_value_but_wget_dash_capital_o_does() -> None:
    assert set(_one("curl -O https://example.com/a.tgz").targets) == {"https://example.com/a.tgz"}
    assert set(_one("wget -O out.tgz https://example.com/a.tgz").targets) == {
        "https://example.com/a.tgz"
    }
