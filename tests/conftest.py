"""Test-process Qt binding selection.

This runs before test-module imports, including direct pyFAI imports.
"""

import os


os.environ["QT_API"] = "pyside6"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_settings(tmp_path, monkeypatch):
    """Keep GUI settings out of %APPDATA% and away from a developer's real settings files."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    dashboard = sys.modules.get("aswaxs_live.app.dashboard")
    if dashboard is not None:
        monkeypatch.setattr(dashboard, "BUILDER_SETTINGS_PATH", tmp_path / "user_builder.json")
        monkeypatch.setattr(dashboard, "LEGACY_BUILDER_SETTINGS_PATH", tmp_path / "no_legacy_builder.json")
    reducer_app = sys.modules.get("aswaxs_live.tools.online_reducer.app")
    if reducer_app is not None:
        monkeypatch.setattr(reducer_app, "SETTINGS_PATH", tmp_path / "user_online.json")
        monkeypatch.setattr(reducer_app, "legacy_settings_file", lambda name: tmp_path / "no_legacy" / name)
