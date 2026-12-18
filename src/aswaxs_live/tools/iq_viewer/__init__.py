"""HDF5 curve discovery, the HDF5 metadata panel and the frame-stability QC tool.

The I-q viewer window itself is now part of the FrameByFrame Viewer
(``aswaxs_live.tools.viewer``), which also shows live and raw-frame curves.
"""

from aswaxs_live.tools.iq_viewer.viewer import H5MetadataPanel

__all__ = ["H5MetadataPanel"]
