"""Single Qt binding boundary for all first-party FrameByFrame GUIs.

Import this module before Matplotlib, pyqtgraph, or pyFAI GUI modules.
External Qt5 applications are launched in separate processes and must never be
imported through this module.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


os.environ["QT_API"] = "pyside6"


def _plugin_dir_candidates(package_dir: Path) -> list[Path]:
    """Known PySide6 plugin layouts, most common first.

    Windows wheels ship ``PySide6/plugins``; Linux and macOS wheels ship
    ``PySide6/Qt/plugins``.
    """
    return [package_dir / "plugins", package_dir / "Qt" / "plugins"]


def _qt_reported_plugin_dir() -> Path | None:
    """Ask Qt itself (covers conda and other non-wheel layouts)."""
    try:
        from PySide6.QtCore import QLibraryInfo
    except ImportError:
        return None
    try:
        location = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    except AttributeError:  # very old PySide6
        location = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    return Path(location) if location else None


def find_pyside6_plugin_dir(package_dir: Path, qt_reported: Path | None = None) -> Path:
    """Return the first plugin directory that contains ``platforms``."""
    candidates = _plugin_dir_candidates(package_dir)
    if qt_reported is not None:
        candidates.append(qt_reported)
    for candidate in candidates:
        if (candidate / "platforms").is_dir():
            return candidate.resolve()
    tried = "\n  ".join(str(candidate / "platforms") for candidate in candidates)
    raise RuntimeError(f"PySide6 platform plugins were not found. Looked in:\n  {tried}")


def _configure_pyside6_plugins() -> tuple[Path, Path]:
    """Pin Qt's plugin lookup to this interpreter's PySide6 installation."""
    spec = importlib.util.find_spec("PySide6")
    locations = spec.submodule_search_locations if spec is not None else None
    if not locations:
        raise RuntimeError("PySide6 is not installed in the active Python environment.")
    package_dir = Path(next(iter(locations))).resolve()
    try:
        plugin_dir = find_pyside6_plugin_dir(package_dir)
    except RuntimeError:
        plugin_dir = find_pyside6_plugin_dir(package_dir, _qt_reported_plugin_dir())
    platform_dir = plugin_dir / "platforms"
    os.environ["QT_PLUGIN_PATH"] = str(plugin_dir)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platform_dir)
    return plugin_dir, platform_dir


PYSIDE6_PLUGIN_PATH, PYSIDE6_PLATFORM_PLUGIN_PATH = _configure_pyside6_plugins()


def _loaded_module(prefix: str) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for name in sys.modules)


def assert_no_mixed_qt() -> None:
    """Reject a process that already contains a competing Qt binding."""
    loaded = [binding for binding in ("PyQt5", "PyQt6") if _loaded_module(binding)]
    if loaded:
        names = ", ".join(loaded)
        raise RuntimeError(
            f"FrameByFrame v6 requires PySide6 only; competing Qt binding loaded: {names}. "
            "Launch Qt5 external tools in their isolated subprocesses."
        )


assert_no_mixed_qt()

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import Property, Signal, Slot  # noqa: E402


QT_API = "pyside6"
QAction = QtGui.QAction
QActionGroup = QtGui.QActionGroup
QShortcut = QtGui.QShortcut


__all__ = [
    "Property",
    "PYSIDE6_PLATFORM_PLUGIN_PATH",
    "PYSIDE6_PLUGIN_PATH",
    "QAction",
    "QActionGroup",
    "QShortcut",
    "QT_API",
    "QtCore",
    "QtGui",
    "QtWidgets",
    "Signal",
    "Slot",
    "assert_no_mixed_qt",
]
