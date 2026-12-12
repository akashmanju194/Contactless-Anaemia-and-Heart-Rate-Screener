"""Sliding-window heart-rate estimator: RGB samples in, BPM + quality out."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from scipy.signal import detrend

from .chrom import chrom_bvp
from .pos import pos_bvp
from .spectral import HR_BAND_HZ, bandpass, estimate_hr, resample_uniform

MIN_VALID_FRACTION = 0.8  # a region needs colour in >= 80% of the window's frames


@dataclass
class HREstimate:
    timestamp: float               # time (s) of the newest sample in the window
    bpm: float                     # spectral-peak heart rate of the chosen region
    snr_db: float                  # its quality score
    reliable: bool                 # snr_db >= threshold (and, if enabled, another region agrees)
    roi: str                       # which region was chosen
    roi_snr: dict[str, float]      # SNR of every candidate region
    bvp: np.ndarray = field(repr=False)  # filtered pulse waveform, for display


class HeartRateEstimator:
    """Keep the last `window_sec` of mean-skin-RGB samples per region and estimate HR.

    Pipeline per region, every estimate:
        irregular samples --resample--> uniform fs
        --POS--> raw pulse --detrend + band-pass--> clean pulse
        --FFT peak--> BPM, --peak vs rest power--> SNR
    The region with the highest SNR wins. Lighting is rarely even across the
    face: a cheek in shadow or a forehead under a fringe gives a noisy signal,
    and averaging it with good regions dilutes the pulse.

    Agreement gate (`agreement_bpm`): a winning region can be a strong peak
    that is not the pulse (a lighting flicker, a head-movement rhythm). If no
    other region finds a rate within `agreement_bpm`, the estimate is marked
    unreliable. None = off.
    """

    def __init__(self, window_sec: float = 10.0, fs: float = 30.0,
                 snr_threshold_db: float = 3.5, band: tuple[float, float] = HR_BAND_HZ,
                 method: str = "pos", agreement_bpm: float | None = None):
        if method not in ("pos", "chrom"):
            raise ValueError(f"unknown rPPG method {method!r}")
        self.method = method
        self.agreement_bpm = agreement_bpm
        self.window_sec = window_sec
        self.fs = fs
        self.snr_threshold_db = snr_threshold_db
        self.band = band
        self._t: deque[float] = deque()
        self._rgb: deque[dict[str, np.ndarray]] = deque()

    def reset(self) -> None:
        self._t.clear()
        self._rgb.clear()

    def add_sample(self, t: float, rgb: Mapping[str, np.ndarray] | np.ndarray) -> None:
        """Add one frame's mean skin colour (R, G, B) at time `t` seconds.

        `rgb` is either one colour, or {region name: colour}. NaN = no data.
        """
        if not isinstance(rgb, Mapping):
            rgb = {"face": rgb}
        self._t.append(t)
        self._rgb.append({k: np.asarray(v, dtype=np.float64) for k, v in rgb.items()})
        while self._t and t - self._t[0] > self.window_sec:
            self._t.popleft()
            self._rgb.popleft()

    @property
    def buffered_sec(self) -> float:
        return self._t[-1] - self._t[0] if len(self._t) > 1 else 0.0

    def ready(self) -> bool:
        # Allow ~5% slack: the oldest sample is dropped as soon as it is > window old.
        return self.buffered_sec >= 0.95 * self.window_sec

    def _region_estimate(self, t: np.ndarray, rgb: np.ndarray):
        valid = np.all(np.isfinite(rgb), axis=1)
        if valid.mean() < MIN_VALID_FRACTION:
            return None
        _, rgb_u = resample_uniform(t[valid], rgb[valid], self.fs)
        raw = pos_bvp(rgb_u, self.fs) if self.method == "pos" else chrom_bvp(rgb_u, self.fs)
        bvp = bandpass(detrend(raw), self.fs, self.band)
        return estimate_hr(bvp, self.fs, self.band), bvp

    def estimate(self) -> HREstimate | None:
        if not self.ready():
            return None
        t = np.fromiter(self._t, dtype=np.float64)
        names = list(self._rgb[-1].keys())
        nan3 = np.full(3, np.nan)

        results = {}
        for name in names:
            rgb = np.stack([s.get(name, nan3) for s in self._rgb])
            r = self._region_estimate(t, rgb)
            if r is not None:
                results[name] = r
        if not results:
            return None

        best = max(results, key=lambda k: results[k][0].snr_db)
        spec, bvp = results[best]
        reliable = spec.snr_db >= self.snr_threshold_db
        if self.agreement_bpm is not None:
            reliable &= any(abs(v[0].bpm - spec.bpm) <= self.agreement_bpm
                            for k, v in results.items() if k != best)
        return HREstimate(timestamp=float(t[-1]), bpm=spec.bpm, snr_db=spec.snr_db,
                          reliable=bool(reliable), roi=best,
                          roi_snr={k: v[0].snr_db for k, v in results.items()}, bvp=bvp)
