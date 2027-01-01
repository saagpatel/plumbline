"""The package and its metadata name the same version."""

from importlib.metadata import version

import plumbline


def test_version_matches_distribution() -> None:
    assert plumbline.__version__ == version("plumbline")
