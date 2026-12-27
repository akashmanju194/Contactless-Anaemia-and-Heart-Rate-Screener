"""One picture in, one measured inner eyelid out (or the reason why not).

Finding and tracing the eyelid is finder.py's job. This file reads photo files, frames the eyelid the
same way for every source, and refuses only what can't be measured: nothing found, too dark, or
overexposed. Unusual light is not a reason to refuse; pallor.py corrects for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import finder

WORK_WIDTH = 320                 # the framed eyelid is measured at this width
MIN_LIGHT = 30                   # median of the eyelid's strongest channel (0-255); below = mostly camera noise
MAX_BURNT = 0.35                 # share of eyelid pixels at the camera's maximum
MIN_EYELID_PX = 40               # an eyelid narrower than this has too few pixels
NOT_FOUND, TOO_DARK, TOO_BRIGHT, TOO_FAR, BOX_SMALL = "not found", "too dark", "too bright", "too far", "box too small"


@dataclass
class EyelidResult:
    ok: bool
    reason: str                  # "" if ok
    image: np.ndarray | None = None      # the framed eyelid at WORK_WIDTH (kept in memory only)
    mask: np.ndarray | None = None       # the measured area in it
    box: tuple[int, int, int, int] | None = None    # in the picture's own pixels
    score: float = 0.0
    sharpness: float = 0.0


def _sharpness(img: np.ndarray, mask: np.ndarray) -> float:
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    return float(cv2.Laplacian(grey, cv2.CV_32F)[cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0].var())


def _finish(crop: np.ndarray, mask: np.ndarray, box, score: float) -> EyelidResult:
    size = (WORK_WIDTH, max(1, round(crop.shape[0] * WORK_WIDTH / crop.shape[1])))
    img = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if crop.shape[1] > WORK_WIDTH else cv2.INTER_LINEAR)
    m = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5
    if m.sum() < 50:
        return EyelidResult(False, NOT_FOUND if score else BOX_SMALL)
    top = img[m].max(axis=1)
    reason = TOO_DARK if np.median(top) < MIN_LIGHT else TOO_BRIGHT if (img[m].min(axis=1) >= 235).mean() + (top >= 254).mean() > MAX_BURNT else ""
    return EyelidResult(not reason, reason, img, m, box, score, _sharpness(img, m))


def analyse(img_bgr: np.ndarray, box=None, thorough: bool = True) -> EyelidResult:
    """Find and frame the inner eyelid. `box` (x, y, w, h in the picture's pixels) was drawn by the person."""
    if box is not None:
        crop, mask = finder.trace_in_box(img_bgr, box)
        return _finish(crop, mask, tuple(box), 0.0)
    found = finder.trace(img_bgr, thorough)
    if found is None:
        return EyelidResult(False, NOT_FOUND)
    r = _finish(found.crop, found.mask, found.box, found.score)
    if r.ok and found.box[2] < MIN_EYELID_PX:
        r.ok, r.reason = False, TOO_FAR
    r.box = found.box
    return r


# ---------------------------------------------------------------- reading photo files

def read_photo(path) -> np.ndarray | None:
    """Read a photo file as sRGB, full size, rotated upright; None if unreadable."""
    with open(path, "rb") as f:
        return decode_photo(f.read())


def decode_photo(data: bytes) -> np.ndarray | None:
    """Like read_photo, for a photo already in memory (JPG, PNG, and on a Mac also iPhone HEIC).

    iPhones store photos in the wider "Display P3" colours, which OpenCV ignores (reds then read too
    weak), so those are converted. Strong reds don't fit in sRGB: the whole picture is darkened a little
    to make room, because cutting them off made good photos look overexposed (until 27 December 2026)."""
    if not data:
        return None
    if data[4:8] == b"ftyp":                                         # HEIC and relatives
        from .heic import to_jpeg
        data = to_jpeg(data) or b"-"
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    head = data[:200_000]
    if b"ICC_PROFILE" not in head or not (b"Display P3" in head or "Display P3".encode("utf-16-be") in head):
        return img
    v = np.arange(256) / 255.0                                       # same tone curve in both spaces
    to_linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    p3_to_srgb = np.array([[1.2249, -0.2247, 0.0], [-0.0420, 1.0419, 0.0], [-0.0197, -0.0786, 1.0979]], np.float32)
    lin = np.maximum(cv2.transform(to_linear[img[..., ::-1]], p3_to_srgb), 0)
    lin = np.minimum(lin / max(1.0, float(np.percentile(lin[::4, ::4].max(axis=2), 99.9))), 1)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)
