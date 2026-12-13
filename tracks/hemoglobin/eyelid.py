"""Find the inner eyelid (conjunctiva) in an eye photo, and check photo quality.

Used the same way on dataset photos (training) and webcam photos (app), so the
model sees the same kind of region in both.

Finding the region (classical, no learned model):
    1. Work on a copy about WORK_WIDTH pixels wide (same scale for every source).
    2. CIELAB a* = how red a pixel is. The inner eyelid is the reddest large
       area near a pulled-down lid; skin, the eye white, iris and lashes are less red.
    3. Otsu's method splits the a* values into "red" and "not red".
    4. Clean up (open/close), keep the largest red blob, fill small holes (glare).
Known weakness (Part C check): it can spill onto pink lid skin, so the region
is usually larger than an expert would draw.

Quality (webcam): "Please retake" if the photo is too dark, too blurry, or no
clear red region is found.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_WIDTH = 320                 # every photo is analysed at this width
MIN_BRIGHTNESS = 60              # mean L* (0-255 scale) of the photo; below = too dark
MIN_SHARPNESS = 2.0              # variance of the Laplacian after a light (sigma 1 px) smoothing at
                                 # WORK_WIDTH; below = blurry. The smoothing stops webcam sensor noise
                                 # from looking "sharp". India photos shrunk to webcam size, with
                                 # noise sd 0-6: sharp p10 3.6-4.2, blurred (sigma 3 px) p90 1.3-1.8.
MIN_REGION_FRAC = 0.02           # red region must cover 2-60% of the photo
MAX_REGION_FRAC = 0.60
MIN_RED_CONTRAST = 6.0           # region's mean a* minus the rest's (8-bit a*); below = no clear eyelid


def to_work_size(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w == WORK_WIDTH:
        return img_bgr
    return cv2.resize(img_bgr, (WORK_WIDTH, max(1, round(h * WORK_WIDTH / w))), interpolation=cv2.INTER_AREA)


def find_conjunctiva(img_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask (same size as `img_bgr`, which should be at WORK_WIDTH) of the reddest blob."""
    a = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[..., 1]
    _, m = cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, WORK_WIDTH // 100) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(a.shape, bool)
    blob = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # fill holes: anything not reachable from outside the blob
    inv = (1 - blob).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])))
    holes = ~np.isin(lab2, list(border)) & (inv == 1)
    return (blob.astype(bool) | holes)


@dataclass
class EyelidResult:
    ok: bool
    reason: str                  # "" if ok, else why the photo should be retaken
    mask: np.ndarray             # at WORK_WIDTH
    image: np.ndarray            # the photo at WORK_WIDTH (kept in memory only)
    brightness: float
    sharpness: float
    region_frac: float
    red_contrast: float


def analyse(img_bgr: np.ndarray, check_quality: bool = True) -> EyelidResult:
    img = to_work_size(img_bgr)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    brightness = float(lab[..., 0].mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    mask = find_conjunctiva(img)
    frac = float(mask.mean())
    a = lab[..., 1].astype(np.float64)
    contrast = float(a[mask].mean() - a[~mask].mean()) if mask.any() and (~mask).any() else 0.0
    reason = ""
    if check_quality:
        if brightness < MIN_BRIGHTNESS:
            reason = "too dark"
        elif sharpness < MIN_SHARPNESS:
            reason = "blurry"
        elif not MIN_REGION_FRAC <= frac <= MAX_REGION_FRAC or contrast < MIN_RED_CONTRAST:
            reason = "inner eyelid not found"
    elif not mask.any():
        reason = "inner eyelid not found"
    return EyelidResult(ok=not reason, reason=reason, mask=mask, image=img, brightness=brightness,
                        sharpness=sharpness, region_frac=frac, red_contrast=contrast)
