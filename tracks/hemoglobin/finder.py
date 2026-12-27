"""Find a pulled-down lower eyelid anywhere in a webcam frame or half-face photo.

The colour rule in eyelid.locate_eyelid ("much redder than the rest, eye white above") misses many
ordinary photos. This is a small learned finder: for every pixel of a 256-pixel copy, a tiny neural
network looks at the colour there and at 32 points around it (near points sharp, far points blurred)
and says how likely it is to be inner eyelid. The best patch gives a box.

It only says WHERE to look. The colour that decides the anemia check is still measured on the
original pixels by the same steps as before (eyelid.find_in_crop).

Trained and tested by eval/eyelid_finder.py on 547 public half-face phone photos with hand-drawn
masks; weights in models/eyelid_finder.npz (gitignored). Runs in about 20 ms with NumPy alone.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "eyelid_finder.npz"
SIZE = 256                               # longest side of the copy that is searched
RADII = (2, 5, 10, 20)
_ANGLES = np.arange(8) * np.pi / 4
OFFSETS = [(0, 0, 0)] + [(k, round(r * np.sin(a)), round(r * np.cos(a))) for k, r in enumerate(RADII, 1) for a in _ANGLES]
PIXEL = 0.5                              # a pixel counts as eyelid from this probability
MIN_PIXELS = 12


def small_copy(img_bgr: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, float]:
    f = size / max(img_bgr.shape[:2])
    return cv2.resize(img_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR), f


def pixel_features(small_bgr: np.ndarray, ys=None, xs=None) -> np.ndarray:
    """(N, 102): Lab at 33 points around each pixel, minus the photo's median Lab, plus that median."""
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
        return z["mean"], z["scale"], [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]


def available() -> bool:
    return _weights() is not None


def probability_map(small_bgr: np.ndarray, weights=None) -> np.ndarray:
    mean, scale, layers = weights or _weights()
    x = (pixel_features(small_bgr) - mean) / scale
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            np.maximum(x, 0, out=x)
    return (1 / (1 + np.exp(-np.clip(x[:, 0], -30, 30)))).reshape(small_bgr.shape[:2])


def find(img_bgr: np.ndarray, weights=None) -> tuple[tuple[int, int, int, int], float] | None:
    """((x, y, w, h) in the photo's own pixels, score 0-1) of the most eyelid-like patch, or None."""
    small, f = small_copy(img_bgr)
    p = cv2.GaussianBlur(probability_map(small, weights).astype(np.float32), (0, 0), 0.8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((p >= PIXEL).astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < MIN_PIXELS or w < 0.8 * h:
            continue
        inside = p[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i]
        weight = float(inside.sum())
        if best is None or weight > best[0]:
            best = weight, float(np.percentile(inside, 80)), (x, y, w, h)
    if best is None:
        return None
    return tuple(round(v / f) for v in best[2]), best[1]
