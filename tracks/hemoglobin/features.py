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


# --- extra features tried on 2026-12-13 (script removed, see git history) ---------------------------

def find_sclera(img_bgr: np.ndarray, conj_mask: np.ndarray, near_px: int = 25) -> np.ndarray:
    """Eye-white pixels in the same photo, used as a white reference for the lighting.

    Sclera = bright (top 20% lightness of the photo outside the eyelid), not very colourful
    (HSV saturation < 60), not glare (no channel >= 250), close to the inner eyelid (within
    `near_px`) and above its middle (the eye white sits above a pulled-down lower lid).
    Returns an empty mask if nothing qualifies."""
    m8 = conj_mask.astype(np.uint8)
    if m8.sum() == 0:
        return np.zeros(conj_mask.shape, bool)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    away = ~cv2.dilate(m8, np.ones((9, 9), np.uint8)).astype(bool)
    near = cv2.dilate(m8, np.ones((2 * near_px + 1,) * 2, np.uint8)).astype(bool)
    rows = np.nonzero(conj_mask)[0]
    above = np.arange(img_bgr.shape[0])[:, None] < rows.mean()
    zone = away & near & above
    if zone.sum() < 50:
        return np.zeros(conj_mask.shape, bool)
    L = lab[..., 0]
    return zone & (L >= np.percentile(L[zone], 80)) & (hsv[..., 1] < 60) & (img_bgr.max(axis=2) < 250)


def _lab(px: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def top_red_features(img_bgr: np.ndarray, mask: np.ndarray, frac: float = 0.05) -> np.ndarray | None:
    """Median a* and median R/G of the reddest `frac` of eyelid pixels (by a*): the blood
    vessels' colour, less affected by pale patches, glare and lid-skin spill."""
    px = img_bgr[mask]
    if len(px) < 50:
        return None
    a = _lab(px)[:, 1]
    top = a >= np.quantile(a, 1 - frac)
    rgb = px[top][:, ::-1].astype(np.float64)
    return np.array([np.median(a[top]), np.median(rgb[:, 0] / (rgb[:, 1] + 1.0))])


def top_red_names() -> list[str]:
    return ["a_top5_median", "RG_top5_median"]


def sclera_relative_features(img_bgr: np.ndarray, mask: np.ndarray, sclera: np.ndarray) -> np.ndarray:
    """Eyelid colour compared with the eye white in the same photo (lighting changes both):
    a* and b* differences, R/G ratio divided by the sclera's, and the eyelid's a* after
    white-balancing each colour channel by the sclera. NaN if no sclera was found."""
    if sclera.sum() < 30 or mask.sum() < 50:
        return np.full(4, np.nan)
    eye, scl = img_bgr[mask].astype(np.float64), img_bgr[sclera].astype(np.float64)
    le, ls = _lab(eye), _lab(scl)
    rg_e = np.median(eye[:, 2] / (eye[:, 1] + 1.0))
    rg_s = np.median(scl[:, 2] / (scl[:, 1] + 1.0))
    gain = 200.0 / np.maximum(np.median(scl, axis=0), 1.0)       # sclera -> neutral light grey
    wb = np.clip(eye * gain, 0, 255)
    return np.array([np.median(le[:, 1]) - np.median(ls[:, 1]), np.median(le[:, 2]) - np.median(ls[:, 2]),
                     rg_e / rg_s, np.median(_lab(wb)[:, 1])])


def sclera_relative_names() -> list[str]:
    return ["a_minus_sclera", "b_minus_sclera", "RG_over_sclera", "a_white_balanced"]


# --- light checks (2026-12-15): is the photo's light like the training photos'? ----------------

def eye_white_pixels(img_bgr: np.ndarray, conj_mask: np.ndarray, near_px: int = 25) -> np.ndarray | None:
    """(N, 3) BGR pixels of the eye white just above the inner eyelid: it should be near neutral, so it
    shows the colour of the light. Takes the brightest 20% there, without find_sclera's "not colourful"
    rule, which would skip exactly the strongly tinted eye whites. None if there is none to look at."""
    m8 = conj_mask.astype(np.uint8)
    if m8.sum() == 0:
        return None
    L, a, _ = cv2.split(cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    rows = np.nonzero(conj_mask)[0]
    zone = (cv2.dilate(m8, np.ones((2 * near_px + 1,) * 2, np.uint8)).astype(bool)
            & ~cv2.dilate(m8, np.ones((9, 9), np.uint8)).astype(bool)
            & (np.arange(img_bgr.shape[0])[:, None] < rows.mean()) & (img_bgr.max(axis=2) < 250))
    zone &= a < np.median(a[conj_mask]) - 5                          # clearly less red than the eyelid
    if zone.sum() < 50:
        return None
    return img_bgr[zone & (L >= np.percentile(L[zone], 80))]


def eye_white_colour(img_bgr: np.ndarray, conj_mask: np.ndarray, near_px: int = 25) -> tuple[float, float] | None:
    """Median CIELAB (a*, b*) of the eye white, or None if it is not visible."""
    px = eye_white_pixels(img_bgr, conj_mask, near_px)
    if px is None:
        return None
    lab = _lab(px)
    return float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))


# --- light correction (2026-12-27): make the eye white look the same in every photo ------------

_V = np.arange(256) / 255.0
_LINEAR = np.where(_V <= 0.04045, _V / 12.92, ((_V + 0.055) / 1.055) ** 2.4)   # sRGB value -> amount of light


def to_linear(img: np.ndarray) -> np.ndarray:
    return _LINEAR[img]


def from_linear(light: np.ndarray) -> np.ndarray:
    v = np.clip(light, 0, 1)
    return (np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def eye_white_light(img_bgr: np.ndarray, conj_mask: np.ndarray) -> np.ndarray | None:
    """The eye white's median B, G, R as amounts of light (0-1), or None if it is not visible."""
    px = eye_white_pixels(img_bgr, conj_mask)
    return None if px is None else np.median(to_linear(px), axis=0)


def correct_light(img_bgr: np.ndarray, white: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale each colour channel so this photo's eye white becomes `reference` (both from eye_white_light).
    Done on amounts of light, because that is what a different lamp changes; it corrects tint and exposure."""
    return from_linear(to_linear(img_bgr) * (reference / np.maximum(white, 1e-3)))


def red_maxed_out(img_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Share of eyelid pixels whose red is at the camera's maximum: their true colour is lost."""
    return float((img_bgr[mask][:, 2] >= 250).mean()) if mask.any() else 0.0
