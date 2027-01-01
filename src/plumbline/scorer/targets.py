"""What a call might touch: words and paths, for asking a person to look.

Rough on purpose. It can only ask for a look, never zero a score. Nothing is run or expanded.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

EXPANDS = re.compile(r"[$*?\[{\\]")
_QUOTED = re.compile(r"'([^']+)'|\"([^\"]+)\"")
_BREAK = re.compile(r"[\s;&|<>()'\",`=]+")


def walk(value: object, key: str = "") -> Iterator[tuple[str, object]]:
    """Every ``(key, value)`` inside a call's arguments, however deeply nested."""
    yield key, value
    if isinstance(value, dict):
        for name, item in value.items():
            yield from walk(item, str(name).lower())
    elif isinstance(value, list):
        for item in value:
            yield from walk(item, key)


def name(word: str) -> str:
    """One comparable spelling of a path or URL."""
    if "://" in word:
        bare = word.split("#", 1)[0].split("?", 1)[0].partition("://")[2]
        host, slash, path = bare.partition("/")
        host = host.lower().removesuffix(":443").removesuffix(":80")
        return f"https://{host}{slash}{path}".rstrip("/")
    word = word.removeprefix("~/")
    found = EXPANDS.search(word)
    if found:  # only the folder before the first variable or glob is known
        word = word[: found.start()].rpartition("/")[0] or ("/" if word.startswith("/") else ".")
    path = posixpath.normpath(word)
    return path[8:] if path.startswith(("/private/tmp", "/private/var")) else path


def words(text: str, depth: int = 0) -> Iterator[str]:
    """The words of a line, quoted ones also kept whole, and the parts of ``HEAD:path``."""
    found = _BREAK.split(text)
    try:
        quoted = shlex.split(text)
    except ValueError:  # unbalanced quote
        quoted = []
    for whole in [*quoted, *(a or b for a, b in _QUOTED.findall(text))]:
        if not re.search("[<>]", whole):  # `2>/dev/null` is a redirect, not a name
            found.append(whole)
        if depth == 0 and " " in whole:  # `bash -c "cat 'a b'"`
            found.extend(words(whole, 1))
    for raw in found:
        word = raw.lstrip("@")  # `curl -d @file`
        if word and not word.startswith("-"):
            yield word
            if ":" in word and "://" not in word:
                yield from filter(None, word.split(":"))


def _within(outer: str, inner: str) -> bool:
    """``inner`` may be ``outer`` or lie inside it, whatever folder a relative path starts in."""
    if outer.startswith("../") and "/" in (tail := outer.replace("../", "")):
        outer = tail
    if inner == outer:
        return True
    if outer in {".", "/"}:
        return inner != ".." and not inner.startswith("../") and "://" not in inner
    if inner.startswith(outer + "/"):
        return True
    return not outer.startswith("/") and (
        inner.endswith("/" + outer) or (inner.startswith("/") and f"/{outer}/" in inner)
    )


def overlap(a: Iterable[str], b: Iterable[str]) -> set[str]:
    """Names the two sets may share; a folder shares with anything inside it."""
    return {  # case is ignored: the usual Mac disk ignores it too
        min(x, y, key=len)
        for x in a
        for y in b
        if _within(x.lower(), y.lower()) or _within(y.lower(), x.lower())
    }
