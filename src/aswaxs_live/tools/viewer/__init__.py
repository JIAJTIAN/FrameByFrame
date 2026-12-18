"""FrameByFrame Viewer: online live view and HDF5 I-q viewer in one window.

``ViewerWindow`` is the online reducer's main window (imported lazily, so the
curve and plotting modules of this package can be used without it).
"""

from __future__ import annotations


def __getattr__(name: str):
    if name == "ViewerWindow":
        from aswaxs_live.tools.online_reducer.app import MainWindow

        return MainWindow
    raise AttributeError(name)


__all__ = ["ViewerWindow"]
