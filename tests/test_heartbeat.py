"""Live 'still working' heartbeat: long, quiet stages print a periodic elapsed-time line in an
interactive terminal so they never look frozen, and stay silent when piped (the dashboard shows
liveness there) or disabled."""

from __future__ import annotations

import io
import time

import pytest
from rich.console import Console

from src import cli


def test_elapsed_str_formats_minutes_and_seconds() -> None:
    assert cli._elapsed_str(0) == "0m00s"
    assert cli._elapsed_str(65) == "1m05s"
    assert cli._elapsed_str(600) == "10m00s"


def test_heartbeat_prints_while_a_stage_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=True, width=100))
    with cli._heartbeat("Transcribe", every=0.02):
        time.sleep(0.09)
    out = buf.getvalue()
    assert "Transcribe" in out and "still working" in out


def test_heartbeat_silent_when_not_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=False))
    with cli._heartbeat("Transcribe", every=0.01):
        time.sleep(0.05)
    assert buf.getvalue() == ""  # piped / dashboard: no heartbeat noise


def test_heartbeat_disabled_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=True))
    monkeypatch.setenv("VIDEOMAKER_NO_HEARTBEAT", "1")
    with cli._heartbeat("Transcribe", every=0.01):
        time.sleep(0.05)
    assert buf.getvalue() == ""
