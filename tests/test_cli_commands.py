"""The command line offers exactly the three commands Plumbline is for."""

import pytest

from plumbline.cli import main


def test_help_lists_only_the_three_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    listed = out[out.index("{") : out.index("}") + 1]
    assert listed == "{record,score,validate-judge}"


@pytest.mark.parametrize(
    "removed",
    [
        "validate-outcome",
        "aggregate-outcomes",
        "query-outcomes",
        "workgraph-shadow",
        "span-to-test",
        "span-gaps",
    ],
)
def test_removed_commands_are_refused(removed, capsys):
    with pytest.raises(SystemExit) as exc:
        main([removed])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
