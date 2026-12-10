"""Colour features of a conjunctiva region (M2 baseline).

Anemia makes the inner eyelid paler: less red relative to green and blue.
We summarise the colour of the conjunctiva pixels with simple statistics:

    R, G, B     mean and 10/25/50/75/90th percentiles
    R/G         per-pixel red-to-green ratio: mean and median
    CIELAB a*   the red-green axis of a perceptual colour space (more
                positive = redder): mean, median, 10th and 90th percentile
    L*, b*      lightness and yellow-blue, means (lighting/sclera context)

`mask` marks which pixels are conjunctiva. For pre-cropped images on a black
background (Ghana dataset), `crop_mask` finds the non-black pixels.
"""

from __future__ import annotations

import cv2
import numpy as np

PCTS = (10, 25, 50, 75, 90)


def crop_mask(img_bgr: np.ndarray, black_thresh: int = 15, erode_px: int = 2) -> np.ndarray:
    """Non-background pixels of a crop on black; eroded to drop blurry edge pixels."""
    mask = (img_bgr.max(axis=2) > black_thresh).astype(np.uint8)
    if erode_px:
        mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8))
    return mask.astype(bool)


def feature_names() -> list[str]:
    names = []
    for c in "RGB":
        names += [f"{c}_mean"] + [f"{c}_p{p}" for p in PCTS]
    names += ["RG_mean", "RG_median", "a_mean", "a_median", "a_p10", "a_p90", "L_mean", "b_mean"]
    return names


def conjunctiva_features(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    px = img_bgr[mask]
    if len(px) < 50:
        return None
    rgb = px[:, ::-1].astype(np.float64)
    feats = []
    for i in range(3):
        feats += [rgb[:, i].mean()] + list(np.percentile(rgb[:, i], PCTS))
    rg = rgb[:, 0] / (rgb[:, 1] + 1.0)
    feats += [rg.mean(), np.median(rg)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    a = lab[:, 1]
    feats += [a.mean(), np.median(a), np.percentile(a, 10), np.percentile(a, 90), lab[:, 0].mean(), lab[:, 2].mean()]
    return np.array(feats, dtype=np.float64)
