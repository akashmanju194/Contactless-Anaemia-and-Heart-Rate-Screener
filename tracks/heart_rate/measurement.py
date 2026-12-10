"""Measurement mode: one heart rate + confidence from a 30-second recording.

The live view shows a new number every second, which flickers. For a demo
(or a screening result) we want one answer. Over a 30 s measurement the
pipeline produces ~21 per-second estimates (each covering the last 10 s;
the first arrives at 10 s). We combine them:

    BPM        = median of the estimates that passed the SNR gate
    agreement  = median absolute deviation (MAD) of those estimates, BPM
    pass rate  = passing estimates / all estimates

    confidence "high"    pass rate >= 70% and MAD <= 3 BPM
               "medium"  pass rate >= 40% and MAD <= 6 BPM
               "low"     anything else with >= 3 passing estimates
               (none)    fewer than 3 passing -> no result, ask to retry

These thresholds were chosen before looking at any dataset results; they
are not tuned. The median ignores a few wild readings; the MAD tells us
whether the passing readings agree with each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

MEASUREMENT_SEC = 30.0
MIN_PASSING = 3


@dataclass
class Measurement:
    bpm: float | None          # None = no result (retry)
    confidence: str            # "high" | "medium" | "low" | "none"
    n_estimates: int
    n_passing: int
    mad_bpm: float             # spread of passing estimates (NaN if none)

    @property
    def pass_rate(self) -> float:
        return self.n_passing / self.n_estimates if self.n_estimates else 0.0


def combine(bpms: Sequence[float], reliable: Sequence[bool]) -> Measurement:
    """Combine the per-second estimates of one measurement into one result."""
    bpms = np.asarray(bpms, float)
    reliable = np.asarray(reliable, bool)
    n, good = len(bpms), bpms[reliable]
    if len(good) < MIN_PASSING:
        return Measurement(None, "none", n, len(good), float("nan"))
    med = float(np.median(good))
    mad = float(np.median(np.abs(good - med)))
    rate = len(good) / n
    if rate >= 0.7 and mad <= 3:
        conf = "high"
    elif rate >= 0.4 and mad <= 6:
        conf = "medium"
    else:
        conf = "low"
    return Measurement(med, conf, n, len(good), mad)
