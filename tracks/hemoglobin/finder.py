"""Find a pulled-down lower eyelid anywhere in a photo or webcam frame, and trace its outline.

A tiny neural network looks at a 256-pixel copy. For every pixel it sees the colour there and at 40
points around it (near points sharp, far points blurred) and says how likely it is to be inner eyelid.

    1. Look at the whole picture and pick the few most likely spots.
    2. Zoom in on each and look again, until the frame around the eyelid stops changing.
    3. Keep the most convincing one. Its outline is the area whose colour is measured.

So a half-face photo and a close-up end up framed the same way. Trained and tested by
eval/eyelid_finder.py; weights in models/eyelid_finder.npz (gitignored). Needs only NumPy and OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "eyelid_finder.npz"
SIZE = 256                               # longest side of the copy that is searched
RADII = (2, 5, 10, 20, 40)
_ANGLES = np.arange(8) * np.pi / 4
OFFSETS = [(0, 0, 0)] + [(k, round(r * np.sin(a)), round(r * np.cos(a))) for k, r in enumerate(RADII, 1) for a in _ANGLES]
PIXEL = 0.5                              # a pixel counts as eyelid from this probability
HINT = 0.3                               # first look: weaker spots are worth zooming in on
SURE = 0.9                               # live video: convincing enough to skip the other spots
MIN_AREA = 0.02                          # of the zoomed-in picture; smaller is a scrap, not an eyelid


@dataclass
class Trace:
    crop: np.ndarray                     # the eyelid framed like a close-up, full-resolution pixels
    mask: np.ndarray                     # inner eyelid in that crop
    box: tuple[int, int, int, int]       # x, y, w, h in the photo's own pixels
    score: float                         # 0-1, how sure the network is


def small_copy(img_bgr: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, float]:
    f = size / max(img_bgr.shape[:2])
    return cv2.resize(img_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR), f


def pixel_features(small_bgr: np.ndarray, ys=None, xs=None) -> np.ndarray:
    """(N, 126): Lab at 41 points around each pixel, minus the picture's median Lab, plus that median."""
    lab = cv2.cvtColor(small_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB) / 50.0
    med = np.median(lab.reshape(-1, 3), axis=0)
    pad = max(RADII) + 1
    levels = [cv2.copyMakeBorder(lab - med if k == 0 else cv2.GaussianBlur(lab - med, (0, 0), RADII[k - 1] / 2.5),
                                 pad, pad, pad, pad, cv2.BORDER_REPLICATE) for k in range(len(RADII) + 1)]
    h, w = lab.shape[:2]
    if ys is None:
        cols = [levels[k][pad + dy:pad + dy + h, pad + dx:pad + dx + w].reshape(-1, 3) for k, dy, dx in OFFSETS]
    else:
        cols = [levels[k][ys + pad + dy, xs + pad + dx] for k, dy, dx in OFFSETS]
    n = len(cols[0])
    return np.concatenate(cols + [np.broadcast_to(med, (n, 3))], axis=1).astype(np.float32)


@lru_cache(maxsize=2)
def _weights(path: Path = MODEL_PATH):
    if not path.exists():
        return None
    with np.load(path) as z:
        n = len([k for k in z.files if k.startswith("w")])
        if z["w0"].shape[0] != 3 * len(OFFSETS) + 3:                 # made by an older version
            return None
        return z["mean"].astype(np.float32), z["scale"].astype(np.float32), [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]


def available() -> bool:
    return _weights() is not None


def probability(img_bgr: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, float]:
    """(how likely each pixel of the small copy is inner eyelid, the copy's scale)."""
    small, f = small_copy(img_bgr, size)
    mean, scale, layers = _weights()
    x = (pixel_features(small) - mean) / scale
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            np.maximum(x, 0, out=x)
    p = (1 / (1 + np.exp(-np.clip(x[:, 0], -30, 30)))).reshape(small.shape[:2])
    return cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.0), f


def _patches(p: np.ndarray, cut: float) -> list[tuple[float, np.ndarray, tuple[int, int, int, int]]]:
    """Connected patches above `cut`: (weight, mask, box), heaviest first."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((p >= cut).astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i][4] >= 6]
    return sorted(((float(p[lab == i].sum()), lab == i, tuple(int(v) for v in stats[i][:4])) for i in keep), key=lambda v: -v[0])


def frame_around(shape, box, least: float = 0) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of a 4:3 frame with the eyelid across most of the width and the eye white above it."""
    H, W = shape[:2]
    x, y, w, h = box
    cw = max(1.4 * max(w, 1.6 * h), least)
    ch, cx, cy = 0.75 * cw, x + w / 2, y + h / 2
    return max(0, round(cx - cw / 2)), max(0, round(cy - 0.62 * ch)), min(W, round(cx + cw / 2)), min(H, round(cy + 0.38 * ch))


def _zoom(img: np.ndarray, box, least: float) -> Trace | None:
    for step in range(4):
        x0, y0, x1, y1 = frame_around(img.shape, box, least if step == 0 else 0)
        crop = img[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 12:
            return None
        p, f = probability(crop)
        found = _patches(p, PIXEL)
        if not found:
            return None
        _, m, (bx, by, bw, bh) = found[0]
        old, box = box, (round(bx / f) + x0, round(by / f) + y0, max(1, round(bw / f)), max(1, round(bh / f)))
        if step and abs(box[2] - old[2]) < 0.12 * old[2] and abs(box[0] - old[0]) < 0.1 * old[2]:
            break
    if m.mean() < MIN_AREA or box[2] < 0.8 * box[3]:
        return None
    mask = cv2.resize(np.where(m, p, 0), crop.shape[1::-1], interpolation=cv2.INTER_LINEAR) >= PIXEL
    return Trace(crop, mask, box, float(np.percentile(p[m], 80) * min(1, m.mean() / 0.05) ** 0.5))


def trace(img_bgr: np.ndarray, thorough: bool = True) -> Trace | None:
    """The most convincing inner eyelid in the picture, or None. `thorough` looks a second time, more
    finely, if the first look finds nothing (for photos; too slow for live video)."""
    H, W = img_bgr.shape[:2]
    for size in (SIZE, 2 * SIZE) if thorough else (SIZE,):
        p, f = probability(img_bgr, size)
        spots = _patches(p, HINT)[:4 if thorough else 2]
        tried = []
        for _, _, b in spots:
            x, y, w, h = (round(v / f) for v in b)
            if any(t.box[0] <= x + w / 2 <= t.box[0] + t.box[2] and t.box[1] <= y + h / 2 <= t.box[1] + t.box[3] for t in tried):
                continue                                             # a piece of an eyelid already traced
            t = _zoom(img_bgr, (x, y, w, h), 0.18 * W)
            if t is not None:
                tried.append(t)
                if t.score >= SURE and not thorough:
                    break
        if tried:
            return max(tried, key=lambda t: t.score)
    return None


def trace_in_box(img_bgr: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """(crop, mask) inside a box drawn by the person. They say it is there, so this always gives an area:
    the network's outline if it has one, else the redder half of the box."""
    x, y, w, h = box
    x0, y0, x1, y1 = frame_around(img_bgr.shape, box)
    crop = img_bgr[y0:y1, x0:x1]
    inside = np.zeros(crop.shape[:2], bool)
    inside[max(0, y - y0):y - y0 + h, max(0, x - x0):x - x0 + w] = True
    if available():
        p, _ = probability(crop)
        m = (cv2.resize(p, crop.shape[1::-1], interpolation=cv2.INTER_LINEAR) >= PIXEL) & inside
        if m.sum() >= 0.12 * inside.sum():
            return crop, m
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    red = cv2.GaussianBlur(lab[..., 1] - 0.5 * lab[..., 2], (0, 0), max(1.0, crop.shape[1] / 200))
    return crop, inside & (red >= np.median(red[inside]))
