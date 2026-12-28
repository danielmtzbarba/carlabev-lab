"""`drl` exits 0 when a command succeeds, whatever the command returns."""

import sys

import pytest

from carlabev_lab.cli import app, tune


@pytest.mark.unit
@pytest.mark.parametrize("command", ["run", "freeze"])
def test_a_successful_tune_command_exits_with_0(monkeypatch, command):
    called = []

    def succeed(argv):
        called.append(argv)
        return object()  # as the study, or the frozen file's path

    monkeypatch.setattr(tune, command, succeed)
    with pytest.raises(SystemExit) as exit_:
        sys.exit(app.main(["tune", command]))  # what the installed script does
    assert called and exit_.value.code in (None, 0)
