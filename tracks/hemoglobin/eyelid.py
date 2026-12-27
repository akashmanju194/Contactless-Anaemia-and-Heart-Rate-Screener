"""Find the inner eyelid (conjunctiva) in an eye photo, and check photo quality.

Used the same way on dataset photos (training) and webcam photos (app), so the
model sees the same kind of region in both.

Finding the region (classical, no learned model):
    1. Work on a copy about WORK_WIDTH pixels wide (same scale for every source).
    2. CIELAB a* = how red a pixel is. The inner eyelid is the reddest large
       area near a pulled-down lid; skin, the eye white, iris and lashes are less red.
    3. Otsu's method splits the a* values into "red" and "not red".
    4. Clean up (open/close), keep the largest red blob, fill small holes (glare).
Wider photos (half a face, warm room light): step 3 marks warm-lit skin as "red" too, so
the eyelid is first located by a warm-light-proof measure (`red_index`) plus the eye white
above it, then cropped from the full-size photo. If that fails the user can draw a box.
Known weakness (Part C check): it can spill onto pink lid skin, so the region
is usually larger than an expert would draw.

Quality (webcam): "Please retake" if the photo is too dark, too blurry, or no
clear red region is found.
Since 2026-12-27 a small learned finder (finder.py) looks first; the colour rules are the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import finder

WORK_WIDTH = 320                 # every photo is analysed at this width
MIN_BRIGHTNESS = 60              # mean L* (0-255 scale) of the photo; below = too dark
MIN_SHARPNESS = 2.0              # variance of the Laplacian after a light (sigma 1 px) smoothing at
                                 # WORK_WIDTH; below = blurry. The smoothing stops webcam sensor noise
                                 # from looking "sharp". India photos shrunk to webcam size, with
                                 # noise sd 0-6: sharp p10 3.6-4.2, blurred (sigma 3 px) p90 1.3-1.8.
MIN_REGION_FRAC = 0.02           # red region must cover 2-60% of the photo
MAX_REGION_FRAC = 0.60
NOT_FOUND = "inner eyelid not found"
MIN_RED_INDEX = 15.0             # region's mean red index (a* - b*/2); below = it is skin, not eyelid.
                                 # 213 Eyes-defy close-ups: lowest 17.7; warm-lit skin: about 2-6,
                                 # red patches on 60 ordinary faces: nearly all below 14.
MIN_BOX_FILL = 0.15              # hand-drawn box: the eyelid found must fill at least this much of it
LOCATE_SIZE = 800                # wider photos: the eyelid is searched for on a copy this big
WIDE = 0.45                      # an eyelid narrower than this share of the picture = a wide photo, so crop first
CLOSE_UP = 0.20                  # the whole-picture colour split worked and the finder's box is narrower than this:
                                 # it is a close-up like the study photos (99% of those), so use the whole picture
MIN_EYELID_PX = 55               # an eyelid narrower than this has too few pixels to measure: come closer
MIN_RED_CONTRAST = 6.0           # region's mean a* minus the rest's (8-bit a*); below = no clear eyelid


def read_photo(path) -> np.ndarray | None:
    """Read a photo file as sRGB, full size, rotated upright; None if unreadable."""
    with open(path, "rb") as f:
        return decode_photo(f.read())


def decode_photo(data: bytes) -> np.ndarray | None:
    """Like read_photo, for a photo already in memory. iPhones store photos in the wider "Display P3"
    colour space, which OpenCV ignores (reds then read too weak), so convert those."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    head = data[:200_000]
    if b"ICC_PROFILE" not in head or not (b"Display P3" in head or "Display P3".encode("utf-16-be") in head):
        return img
    v = np.arange(256) / 255.0                                       # same tone curve in both spaces
    to_linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    p3_to_srgb = np.array([[1.2249, -0.2247, 0.0], [-0.0420, 1.0419, 0.0], [-0.0197, -0.0786, 1.0979]], np.float32)
    lin = np.clip(cv2.transform(to_linear[img[..., ::-1]], p3_to_srgb), 0, 1)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)


def to_work_size(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w == WORK_WIDTH:
        return img_bgr
    return cv2.resize(img_bgr, (WORK_WIDTH, max(1, round(h * WORK_WIDTH / w))), interpolation=cv2.INTER_AREA)


def find_conjunctiva(img_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask (same size as `img_bgr`, which should be at WORK_WIDTH) of the reddest blob."""
    a = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[..., 1]
    _, m = cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _largest_filled_blob(m)


def _largest_filled_blob(m: np.ndarray) -> np.ndarray:
    k = max(3, WORK_WIDTH // 100) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, bool)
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


def red_index(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lightness 0-100, a* - b*/2). Warm light adds red AND yellow, so warm-lit skin has a high a*
    but a low red index; the inner eyelid is high in both. Used only to FIND the eyelid: the
    model's colour features are always measured on the photo's own, uncorrected colours."""
    lab = cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return lab[..., 0], cv2.GaussianBlur(lab[..., 1] - 0.5 * lab[..., 2], (0, 0), 1.5)


def locate_eyelid(img_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find a pulled-down lower eyelid anywhere in a wider photo (half a face, a hand, a room...).

    No face landmarks: looks for a wide blob that is much redder than the rest of the photo AND has
    eye white directly above it, which nails, lips, ears and blemishes do not. Searches a copy at
    most LOCATE_SIZE pixels across; returns (x, y, w, h) in the ORIGINAL photo's pixels."""
    H, W = img_bgr.shape[:2]
    s = min(1.0, LOCATE_SIZE / max(H, W))
    d = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    L, r = red_index(d)
    h, w = r.shape
    med = float(np.median(r))
    found = []                                                       # (score, x, y, w, h)
    for step in range(6, 26, 2):                                     # several cut-offs: pale to vivid eyelids
        m = cv2.morphologyEx((r > med + step).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if area < 3e-4 * h * w or bw < 0.04 * w or bw < 1.2 * bh:
                continue
            blob = lab[y:y + bh, x:x + bw] == i
            y0 = max(0, y - int(0.6 * bw))
            around = np.ones((y + bh - y0, bw), bool)
            around[y - y0:] &= ~blob
            white = (r[y0:y + bh, x:x + bw] < med - 5) & (L[y0:y + bh, x:x + bw] > 55)
            if around.sum() < 50 or white[around].mean() < 0.15:
                continue
            contrast = float(r[y:y + bh, x:x + bw][blob].mean()) - med
            found.append((contrast * min(float(white[around].mean()), 0.5) * (bw / w) ** 0.5, x, y, bw, bh))
    if not found:
        return None
    _, x, y, bw, bh = max(found)
    # the best cut-off often keeps only the reddest part: widen to the largest passing blob around it
    cx, cy = x + bw / 2, y + bh / 2
    _, x, y, bw, bh = max((f for f in found if f[1] <= cx <= f[1] + f[3] and f[2] <= cy <= f[2] + f[4]),
                          key=lambda f: f[3])
    return round(x / s), round(y / s), round(bw / s), round(bh / s)


def crop_around(img_bgr: np.ndarray, box) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Full-resolution 4:3 crop framed like the training photos (eyelid across most of the width, eye
    white above it). Also returns `box` in the crop's own pixels."""
    H, W = img_bgr.shape[:2]
    x, y, bw, bh = box
    cw = 1.4 * max(bw, 1.6 * bh)
    ch = 0.75 * cw
    cx, cy = x + bw / 2, y + bh / 2
    x0, x1 = max(0, round(cx - cw / 2)), min(W, round(cx + cw / 2))
    y0, y1 = max(0, round(cy - 0.62 * ch)), min(H, round(cy + 0.38 * ch))
    return img_bgr[y0:y1, x0:x1], (x - x0, y - y0, bw, bh)


def _three_class_cutoff(g: np.ndarray) -> int:
    """Upper cut-off of a 3-class Otsu split (eye white+iris / skin / inner eyelid) of an 8-bit image."""
    p = np.bincount(g.ravel(), minlength=256) / g.size
    w, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    i, j = np.triu_indices(255, 1)                                   # i < j: the two cut-offs
    score = np.zeros(len(i))
    for wk, mk in ((w[i], mu[i]), (w[j] - w[i], mu[j] - mu[i]), (1 - w[j], mu[-1] - mu[j])):
        score += np.where(wk > 1e-6, mk ** 2 / np.maximum(wk, 1e-6), 0)
    return int(j[np.argmax(score)])


def find_in_crop(img_bgr: np.ndarray, box=None) -> np.ndarray:
    """Like find_conjunctiva, for a crop of a wider photo: uses the red index (skin is in view and may be
    warm-lit) and, if given, keeps only pixels inside `box` (x, y, w, h)."""
    _, r = red_index(img_bgr)
    g = np.clip(100 + 2 * r, 0, 255).astype(np.uint8)
    m = (g > _three_class_cutoff(g)).astype(np.uint8)
    if box is None:
        return _largest_filled_blob(m)
    # The user says the eyelid is in here, so trust that. A pale or shadowed eyelid may fail the split above:
    # then split the box itself into redder / less red, and last of all take the whole box.
    x, y, w, h = box
    x0, y0, x1, y1 = max(0, x), max(0, y), min(m.shape[1], x + w), min(m.shape[0], y + h)
    sub = g[y0:y1, x0:x1]
    if sub.size == 0:
        return np.zeros(m.shape, bool)
    t, _ = cv2.threshold(sub, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for part in (m[y0:y1, x0:x1], (sub > t).astype(np.uint8), np.ones_like(sub)):
        inside = np.zeros_like(m)
        inside[y0:y1, x0:x1] = part
        blob = _largest_filled_blob(inside)
        if blob.sum() >= MIN_BOX_FILL * sub.size:
            return blob
    return blob


def analyse(img_bgr: np.ndarray, check_quality: bool = True, box=None) -> EyelidResult:
    """Find the inner eyelid and check the photo.

    Close-up (eyelid fills the photo, like the training photos): the whole photo is used.
    Wider photo: the eyelid is located first and the same steps run on a crop around it.
    `box` (x, y, w, h in photo pixels): drawn by the user; only looks inside it."""
    if box is not None:
        crop, b = crop_around(img_bgr, box)
        return _analyse_crop(crop, b)
    res = _analyse_whole(img_bgr, check_quality)
    if not check_quality:
        return res
    wide, found = search(img_bgr)
    if wide.ok and not (res.ok and found[2] < CLOSE_UP * img_bgr.shape[1]):
        return wide
    if res.ok or res.reason == "too dark":
        return res
    if wide.reason == "far":
        return wide
    if res.reason != NOT_FOUND:
        return res
    found = locate_eyelid(img_bgr)
    if found is None:
        return res
    crop, _ = crop_around(img_bgr, found)
    return _analyse_crop(crop, None)


def search(img_bgr: np.ndarray) -> tuple[EyelidResult, tuple[int, int, int, int] | None]:
    """Wide photo or webcam frame: (result, box) of the eyelid the learned finder sees. box = None and
    reason NOT_FOUND if it sees none, or if the eyelid fills the picture (then use the whole of it)."""
    found = finder.find(img_bgr) if finder.available() else None
    if found is None or found[0][2] > WIDE * img_bgr.shape[1]:
        return EyelidResult(False, NOT_FOUND, np.zeros((1, 1), bool), img_bgr[:1, :1], 0.0, 0.0, 0.0, 0.0), None
    box = found[0]
    crop, inner = crop_around(img_bgr, box)
    res = _analyse_crop(crop, None)
    if not res.ok and res.reason == NOT_FOUND:
        res = _analyse_crop(crop, inner)          # the colour split went elsewhere in the crop: look inside the box
    if box[2] < MIN_EYELID_PX:
        res.ok, res.reason = False, "far"
    return res, box


def _measure(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    return lab[..., 1].astype(np.float64), float(lab[..., 0].mean()), float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _contrast(v, mask) -> float:
    return float(v[mask].mean() - v[~mask].mean()) if mask.any() and (~mask).any() else 0.0


def _analyse_whole(img_bgr, check_quality: bool) -> EyelidResult:
    img = to_work_size(img_bgr)
    a, brightness, sharpness = _measure(img)
    mask = find_conjunctiva(img)
    frac, contrast = float(mask.mean()), _contrast(a, mask)
    reason = ""
    if check_quality:
        if brightness < MIN_BRIGHTNESS:
            reason = "too dark"
        elif sharpness < MIN_SHARPNESS:
            reason = "blurry"
        elif (not MIN_REGION_FRAC <= frac <= MAX_REGION_FRAC or contrast < MIN_RED_CONTRAST
              or red_index(img)[1][mask].mean() < MIN_RED_INDEX):
            reason = NOT_FOUND
    elif not mask.any():
        reason = NOT_FOUND
    return EyelidResult(not reason, reason, mask, img, brightness, sharpness, frac, contrast)


def _analyse_crop(crop, box) -> EyelidResult:
    img = to_work_size(crop)             # averages the full-resolution pixels: colours are kept
    if box is not None:
        f = img.shape[1] / crop.shape[1]
        box = tuple(round(v * f) for v in box)
    a, brightness, sharpness = _measure(img)
    mask = find_in_crop(img, box)
    frac, contrast = float(mask.mean()), _contrast(a, mask)
    reason = ""
    if brightness < MIN_BRIGHTNESS:
        reason = "too dark"
    elif sharpness < MIN_SHARPNESS:
        reason = "blurry"
    elif box is not None:                # the user marked it: no redness rules (they would refuse pale eyelids)
        reason = "" if mask.sum() >= 50 else "box too small"
    else:
        r = red_index(img)[1]
        if (not MIN_REGION_FRAC <= frac <= MAX_REGION_FRAC or _contrast(r, mask) < MIN_RED_CONTRAST
                or r[mask].mean() < MIN_RED_INDEX):
            reason = NOT_FOUND
    return EyelidResult(not reason, reason, mask, img, brightness, sharpness, frac, contrast)
