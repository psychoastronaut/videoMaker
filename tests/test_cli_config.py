"""CLI usability additions: config override, --online/--offline, `config set/get`, shell dispatch."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from src import cli
from src import common as c

runner = CliRunner()

SAMPLE = """\
theme: terminal
stock_media:
  enabled: false            # toggle me
  video:
    enabled: true
    min_height: 720
cutouts:
  max_component_gap: 0.12   # keep comment
"""


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate episodes in a tmp dir and clear global connectivity state around each test."""
    monkeypatch.setenv(c.ENV_EPISODES, str(tmp_path))
    monkeypatch.delenv(c.ENV_OFFLINE, raising=False)
    monkeypatch.delenv(c.ENV_CONFIG, raising=False)
    c.set_config_override(None)
    yield
    c.set_config_override(None)


def _episode(tmp_path: Path, name: str = "ep-x", text: str = SAMPLE) -> Path:
    ep = tmp_path / name
    ep.mkdir(parents=True)
    (ep / "config.yaml").write_text(text, encoding="utf-8")
    return ep


# --------------------------------------------------------------------------- helpers

def test_yaml_literal_and_scalar_roundtrip() -> None:
    assert c._yaml_literal(True) == "true"
    assert c._yaml_literal(0.12) == "0.12"
    assert c._yaml_literal("two words") == "two words"
    out = c.set_yaml_scalar(SAMPLE, "stock_media.enabled", True)
    assert "enabled: true            # toggle me" in out  # comment + layout kept
    assert c.set_yaml_scalar(SAMPLE, "stock_media.video.min_height", 1080).count("min_height: 1080")
    assert "max_component_gap: 0.2   # keep comment" in c.set_yaml_scalar(
        SAMPLE, "cutouts.max_component_gap", 0.2)
    assert c.set_yaml_scalar(SAMPLE, "stock_media.ghost", 1) is None  # missing key -> no rewrite


def test_config_override_wins_over_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ep = _episode(tmp_path)
    monkeypatch.setenv(c.ENV_CONFIG, str(ep / "config.yaml"))
    assert c.load_config()["stock_media"]["enabled"] is False
    c.set_config_override({"stock_media": {"enabled": True}})
    assert c.load_config()["stock_media"]["enabled"] is True


# --------------------------------------------------------------------------- connectivity flags

def test_apply_connectivity_online_and_offline() -> None:
    cli._apply_connectivity(online=False, offline=True)
    assert os.environ.get(c.ENV_OFFLINE) == "1"
    c.set_config_override(None)
    os.environ.pop(c.ENV_OFFLINE, None)
    cli._apply_connectivity(online=True, offline=False)
    assert c.ENV_OFFLINE not in os.environ
    assert c.load_config().get("stock_media", {}).get("enabled") is True  # forced on


def test_apply_connectivity_rejects_both() -> None:
    with pytest.raises(typer.Exit):
        cli._apply_connectivity(online=True, offline=True)


# --------------------------------------------------------------------------- config set/get

def test_config_set_changes_existing_key_and_keeps_comment(tmp_path: Path) -> None:
    _episode(tmp_path)
    res = runner.invoke(cli.app, ["config", "set", "ep-x", "stock_media.enabled", "true"])
    assert res.exit_code == 0, res.output
    text = (tmp_path / "ep-x" / "config.yaml").read_text()
    assert "enabled: true            # toggle me" in text


def test_config_set_rejects_unknown_key(tmp_path: Path) -> None:
    _episode(tmp_path)
    res = runner.invoke(cli.app, ["config", "set", "ep-x", "stock_media.ghost", "1"])
    assert res.exit_code == 1 and "not already" in res.output


def test_config_get_prints_effective_value(tmp_path: Path) -> None:
    _episode(tmp_path)
    res = runner.invoke(cli.app, ["config", "get", "ep-x", "stock_media.enabled"])
    assert res.exit_code == 0 and "stock_media.enabled = False" in res.output


# --------------------------------------------------------------------------- shell dispatch

def test_shell_dispatch_runs_a_command(tmp_path: Path) -> None:
    _episode(tmp_path)
    cli._dispatch("config set ep-x stock_media.video.min_height 1080")
    assert "min_height: 1080" in (tmp_path / "ep-x" / "config.yaml").read_text()


def test_bare_invocation_enters_shell_and_exits(tmp_path: Path) -> None:
    res = runner.invoke(cli.app, [], input="exit\n")
    assert res.exit_code == 0 and "shell" in res.output


def test_shell_runs_typed_commands(tmp_path: Path) -> None:
    _episode(tmp_path)
    res = runner.invoke(cli.app, [], input="config get ep-x stock_media.enabled\nexit\n")
    assert res.exit_code == 0 and "stock_media.enabled = False" in res.output
