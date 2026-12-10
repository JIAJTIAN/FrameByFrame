"""Optional ring enhancement of the image handed to pyFAI-calib2.

pyFAI-calib2 picks a ring as a connected region of pixels brighter than a
heavily blurred copy of the image (pyFAI.massif). In a count-starved frame
(Eig1M WAXS AgBh: median 0 counts, 90% of pixels <= 2) pixels flicker above
and below that level, so a click yields specks instead of the ring, even
though the eye, which averages along the arc, sees the ring clearly.

Calibration only uses ring *positions*. The steps here are symmetric filters,
smooth-background removal and pixel-wise monotonic compression, which keep
ring maxima in place (measured on the 2026 Eig1M AgBh frames: < 0.1 px for the
strong rings with smoothing + background removal). The result is for ring
picking only; integration and reduction always use the raw image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

# No detector pixel holds 2^31 counts in one frame: Eiger gaps/defects are 2^32-1, int32 max marks bad pixels.
INVALID_COUNT_THRESHOLD = 2**31 - 1
COMPRESSIONS = ("sqrt", "log", "none")


@dataclass
class RingEnhancement:
    enabled: bool = True
    smooth_px: float = 3.0  # Gaussian sigma; joins the scattered counts of a weak ring into a band
    background_px: float = 40.0  # width of the smooth background removed (0 = off); much wider than a ring
    compression: str = "sqrt"  # sqrt | log | none: weak outer rings vs strong inner ones
    hot_pixel_filter: bool = False  # 3x3 median before anything else

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def invalid_pixel_mask(image: np.ndarray) -> np.ndarray:
    """Pixels that never hold data: detector gaps, overflow markers, negative flags, NaN."""
    data = np.asarray(image)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(data) | (data < 0) | (data >= INVALID_COUNT_THRESHOLD)


def sum_frames(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Sum calibrant frames; a pixel invalid in any frame is invalid in the sum."""
    if not images:
        raise ValueError("No frames to sum.")
    shape = np.shape(images[0])
    invalid = np.zeros(shape, dtype=bool)
    total = np.zeros(shape, dtype=np.float64)
    for image in images:
        if np.shape(image) != shape:
            raise ValueError(f"Frame shape {np.shape(image)} differs from {shape}.")
        bad = invalid_pixel_mask(image)
        invalid |= bad
        total += np.where(bad, 0.0, np.asarray(image, dtype=np.float64))
    total[invalid] = 0.0
    return total, invalid


def _masked_gaussian(data: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores invalid pixels, so module gaps do not leave dark edges that look like rings."""
    weights = ndimage.gaussian_filter(valid.astype(np.float64), sigma)
    blurred = ndimage.gaussian_filter(np.where(valid, data, 0.0), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weights > 1e-3, blurred / weights, 0.0)


def enhance_rings(image: np.ndarray, invalid: np.ndarray, settings: RingEnhancement) -> np.ndarray:
    """Image for ring picking only (float32, invalid pixels set to 0)."""
    valid = ~np.asarray(invalid, dtype=bool)
    data = np.where(valid, np.asarray(image, dtype=np.float64), 0.0)
    if not settings.enabled:
        return data.astype(np.float32)
    if settings.hot_pixel_filter:
        data = np.where(valid, ndimage.median_filter(data, size=3), 0.0)
    if settings.smooth_px > 0:
        data = _masked_gaussian(data, valid, float(settings.smooth_px))
    if settings.background_px > 0:
        data = np.clip(data - _masked_gaussian(data, valid, float(settings.background_px)), 0.0, None)
    if settings.compression == "sqrt":
        data = np.sqrt(np.clip(data, 0.0, None))
    elif settings.compression == "log":
        data = np.log1p(np.clip(data, 0.0, None))
    elif settings.compression != "none":
        raise ValueError(f"Unknown compression {settings.compression!r}; use one of {COMPRESSIONS}.")
    data[~valid] = 0.0
    return data.astype(np.float32)


def display_limits(image: np.ndarray, invalid: np.ndarray | None = None) -> tuple[float, float]:
    """Colour limits from the valid pixels, so a few overflow pixels do not turn the view black."""
    data = np.asarray(image, dtype=np.float64)
    keep = np.isfinite(data) if invalid is None else (~invalid & np.isfinite(data))
    if not np.any(keep):
        return 0.0, 1.0
    low, high = np.percentile(data[keep], [1.0, 99.5])
    return float(low), float(high if high > low else low + 1.0)
