"""CHROM rPPG algorithm (de Haan & Jeanne, IEEE TBME 2013).

The main alternative to POS. Both cancel the colour change caused by motion
and lighting, which affects R, G and B roughly equally ("specular" and
intensity changes), while keeping the pulse, which changes the skin's
chromaticity. CHROM builds two chrominance signals assuming a standard skin
tone:
    X = 3R - 2G            Y = 1.5R + G - 1.5B
(on colour normalised by its short-time mean), then
    S = X - alpha * Y,     alpha = std(X) / std(Y)
so whatever X and Y share (mostly motion) cancels. Computed in short
overlapping windows (Hann-weighted overlap-add), like POS.
"""

from __future__ import annotations

import numpy as np


def chrom_bvp(rgb: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """(N, 3) R,G,B trace at `fs` Hz -> 1-D pulse signal."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("rgb must have shape (N, 3)")
    n = rgb.shape[0]
    win = int(np.ceil(window_sec * fs))
    win += win % 2                                  # even length for 50% hop
    out = np.zeros(n)
    if n < win:
        return out
    hop = win // 2
    hann = np.hanning(win)
    for start in range(0, n - win + 1, hop):
        block = rgb[start:start + win]
        mean = block.mean(axis=0)
        if np.any(mean <= 0):
            continue
        cn = block / mean
        x = 3 * cn[:, 0] - 2 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        sy = y.std()
        alpha = x.std() / sy if sy > 1e-12 else 0.0
        s = x - alpha * y
        out[start:start + win] += hann * (s - s.mean())
    return out
