"""Face landmarks -> forehead / cheek regions -> mean skin colour per frame.

Uses MediaPipe's FaceLandmarker task (the current API for the 468-point
Face Mesh; the old `mp.solutions.face_mesh` was removed in MediaPipe 0.10.30+).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# Face Mesh landmark indices outlining each region. We take the convex hull
# of these points, so their order doesn't matter. Left/right are the
# *subject's* left/right. Regions avoid eyes, brows, nostrils and lips,
# which move or aren't skin.
ROI_LANDMARKS: dict[str, list[int]] = {
    "forehead": [10, 338, 297, 332, 333, 334, 296, 336, 9, 107, 66, 105, 104, 103, 67, 109],
    "right_cheek": [116, 117, 118, 119, 100, 142, 203, 206, 216, 192, 213, 147, 123],
    "left_cheek": [345, 346, 347, 348, 329, 371, 423, 426, 436, 416, 433, 376, 352],
}

# Shrink each polygon toward its centre so that small landmark jitter
# doesn't pull hair, eyebrows or background into the region.
ROI_SHRINK = 0.85

# Optional extra candidate: the whole face oval (includes eyes and mouth, but
# averages ~10x more pixels, so sensor noise drops). It competes with the other
# regions but is NOT part of the "all" average (mean_rgb), as in tuning.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FACE_SHRINK = 0.95

# Skin filter (see `_skin_mean`).
# 1) A pixel counts as skin if its chroma (Cr, Cb in YCrCb space) lies in a box
#    that covers human skin tones across ethnicities (Chai & Ngan, 1999).
#    Chroma ignores brightness, so this works for light and dark skin alike;
#    it rejects hair, eyebrows, glasses frames and background.
# 2) Of those, drop the darkest and brightest 10% by luma (Y): shadows and
#    specular glare (shiny forehead) carry motion and light changes, not pulse.
SKIN_CR = (133, 173)
SKIN_CB = (77, 127)
LUMA_TRIM_PCT = (10, 90)
MIN_SKIN_FRACTION = 0.3  # below this the chroma box is probably wrong for this
                         # camera/light, so fall back to all pixels (luma-trimmed)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


@dataclass
class FrameROIs:
    polygons: dict[str, np.ndarray]   # name -> (K, 2) int pixel coords
    roi_rgb: dict[str, np.ndarray]    # name -> (3,) mean R,G,B of kept pixels (NaN if none)
    mean_rgb: np.ndarray              # (3,) pixel-count-weighted mean over all regions
    pixel_count: int                  # pixels kept, all regions
    skin_fraction: float              # kept / total pixels inside the polygons


class FaceROITracker:
    """Runs FaceLandmarker on each frame and averages skin colour in the ROIs."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, skin_filter: bool = True,
                 face_region: bool = False):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found at {model_path}. "
                "Run scripts/get_model.sh to download it.")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,  # uses tracking between frames
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self.skin_filter = skin_filter
        self.face_region = face_region

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameROIs | None:
        """Return ROI polygons and mean colours, or None if no face is found."""
        timestamp_ms = max(timestamp_ms, self._last_ts_ms + 1)  # must strictly increase
        self._last_ts_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        lm = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        polygons, roi_rgb = {}, {}
        sums, kept_total, area_total = np.zeros(3), 0, 0
        for name, idx in ROI_LANDMARKS.items():
            poly = _shrunk_hull(pts[idx], ROI_SHRINK)
            polygons[name] = poly
            pixels = _pixels_in_polygon(rgb, poly)
            area_total += len(pixels)
            mean, kept = _skin_mean(pixels) if self.skin_filter else _plain_mean(pixels)
            roi_rgb[name] = mean
            if kept:
                sums += mean * kept
                kept_total += kept
        if kept_total == 0:
            return None
        if self.face_region:
            poly = _shrunk_hull(pts[FACE_OVAL], FACE_SHRINK)
            pixels = _pixels_in_polygon(rgb, poly)
            polygons["face"] = poly
            roi_rgb["face"] = (_skin_mean(pixels) if self.skin_filter else _plain_mean(pixels))[0]
        return FrameROIs(polygons=polygons, roi_rgb=roi_rgb, mean_rgb=sums / kept_total,
                         pixel_count=kept_total, skin_fraction=kept_total / max(area_total, 1))


def _shrunk_hull(points: np.ndarray, factor: float) -> np.ndarray:
    hull = cv2.convexHull(points).reshape(-1, 2)
    centre = hull.mean(axis=0)
    return np.round(centre + factor * (hull - centre)).astype(np.int32)


def _pixels_in_polygon(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """(N, 3) pixels inside `poly`, masked on its bounding box only (fast)."""
    h, w = img.shape[:2]
    x0, y0 = np.clip(poly.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(poly.max(axis=0) + 1, 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), dtype=img.dtype)
    crop = img[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly - [x0, y0], 1)
    return crop[mask.astype(bool)]


def _plain_mean(pixels: np.ndarray) -> tuple[np.ndarray, int]:
    if len(pixels) == 0:
        return np.full(3, np.nan), 0
    return pixels.mean(axis=0, dtype=np.float64), len(pixels)


def _skin_mean(pixels_rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Mean RGB of the pixels that look like evenly lit skin."""
    n = len(pixels_rgb)
    if n == 0:
        return np.full(3, np.nan), 0
    ycrcb = cv2.cvtColor(pixels_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    y, cr, cb = ycrcb[:, 0], ycrcb[:, 1], ycrcb[:, 2]
    skin = (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])
    if skin.sum() < MIN_SKIN_FRACTION * n:
        skin = np.ones(n, dtype=bool)
    lo, hi = np.percentile(y[skin], LUMA_TRIM_PCT)
    keep = skin & (y >= lo) & (y <= hi)
    if not keep.any():
        return np.full(3, np.nan), 0
    return pixels_rgb[keep].mean(axis=0, dtype=np.float64), int(keep.sum())
