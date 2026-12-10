"""POS (Plane-Orthogonal-to-Skin) rPPG algorithm.

Reference: W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan,
"Algorithmic Principles of Remote PPG", IEEE TBME 64(7), 2017
(first released 2016). Written from the paper; the rPPG-Toolbox
`unsupervised_methods/methods/POS_WANG.py` was used only as a
cross-check for window length and overlap-add.

The idea, in three steps, for each short window (~1.6 s) of skin colour:

1. Temporal normalisation: divide R, G, B by their mean over the window.
   This removes the (unknown) light-source colour and skin tone, so every
   channel hovers around 1.0. What is left are small relative changes.

2. Projection: those changes come from two things:
     - blood volume (the pulse), which changes colour mostly in G vs R/B
     - "specular"/intensity changes (motion, light flicker), which change
       all three channels roughly equally (along the [1,1,1] direction).
   POS projects onto a plane orthogonal to [1,1,1] (the "skin tone"
   direction after normalisation), using two axes:
       S1 = G - B
       S2 = -2R + G + B
   Intensity changes cancel out in both; the pulse survives.

3. Alpha tuning: combine the two projections as h = S1 + (std(S1)/std(S2)) * S2.
   Whatever distortion is left shows up in opposite phase in S1 and S2,
   so weighting by their std ratio cancels it while the pulse adds up.

Each window's h is made zero-mean and overlap-added into the output,
which gives a smooth blood-volume-pulse (BVP) signal.
"""

from __future__ import annotations

import numpy as np

# Rows are the two projection axes, columns are (R, G, B).
POS_PROJECTION = np.array([[0.0, 1.0, -1.0],
                           [-2.0, 1.0, 1.0]])


def pos_bvp(rgb: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """Turn a (N, 3) RGB trace sampled at `fs` Hz into a 1-D pulse signal.

    `rgb` must be in R, G, B column order (OpenCV gives B, G, R: flip it first).
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("rgb must have shape (N, 3)")

    n_samples = rgb.shape[0]
    win = int(np.ceil(window_sec * fs))  # ~48 samples at 30 fps
    bvp = np.zeros(n_samples)
    if n_samples < win:
        return bvp

    for end in range(win, n_samples + 1):
        start = end - win
        block = rgb[start:end]                       # (win, 3)
        mean = block.mean(axis=0)
        if np.any(mean <= 0):
            continue                                 # dark / invalid frame
        cn = block / mean                            # step 1: normalise
        s = POS_PROJECTION @ cn.T                    # step 2: (2, win)
        std2 = s[1].std()
        alpha = s[0].std() / std2 if std2 > 1e-12 else 0.0
        h = s[0] + alpha * s[1]                      # step 3: alpha tuning
        bvp[start:end] += h - h.mean()               # overlap-add
    return bvp
