"""Stable project paths that do not depend on a module's package depth."""

import os
from pathlib import Path
import sys


PACKAGE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PACKAGE_DIR.parent
PROJECT_DIR = SOURCE_DIR.parent
PLAYGROUND_DIR = PROJECT_DIR.parent



def user_config_dir() -> Path:
    """Per-user folder for GUI settings; works the same from a clone or an installed package.

    ``%APPDATA%\\FrameByFrame`` on Windows, ``$XDG_CONFIG_HOME/FrameByFrame``
    (default ``~/.config/FrameByFrame``) elsewhere. Not created here.
    """
    appdata = os.environ.get("APPDATA")
    if sys.platform == "win32" and appdata:
        return Path(appdata) / "FrameByFrame"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "FrameByFrame"


def settings_file(name: str) -> Path:
    """Where a GUI settings file named *name* is read from and saved to."""
    return user_config_dir() / name


def legacy_settings_file(name: str) -> Path:
    """Where *name* lived before 6.2.1 (the clone's root); read once if the new file is missing."""
    return PROJECT_DIR / name
