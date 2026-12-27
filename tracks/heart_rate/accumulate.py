"""Heart rate by adding up evidence over the whole recording.

Why: the older rule (measurement.py) judges each 10 s window alone, keeps a window
only if its pulse peak is strong, and needs 40% of windows to be strong. On an
ordinary laptop webcam only 4-18% were (eval/logs, December 2026), so it nearly always
ended in "Please retry", although the weak peaks piled up at the right heart rate.

How: noise puts its peak somewhere else in every window; the pulse keeps coming
back at the same place. So
    1. POS pulse signal for two skin regions ("all" = forehead + cheeks, "face" = whole oval),
    2. a spectrum for every 8 s window (one per second), each scaled to the same total,
       square-rooted so that no single window can dominate,
    3. average all of them: noise flattens out, the pulse stands up,
    4. the peak of the average = heart rate.

Two numbers say whether to trust it:
    contrast  height of the peak / height of the next-highest separate peak
    votes     share of single windows whose own peak lies within 8 BPM of it

A reading is given as soon as both have been good for 3 checks in a row (15 s at the
earliest). If that never happens, the 60 s total is accepted with looser limits and
marked "medium". Otherwise there is no reading. Settings were picked on the tune
patients and checked once on the test patients: results/hr_accumulate.md.

A lost face does not restart anything: windows that touch the gap are left out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np
from scipy.signal import detrend

from .spectral import HR_BAND_HZ, bandpass, resample_uniform

FS = 30.0
NFFT = 4096
REGIONS = ("all", "face")
_F = np.fft.rfftfreq(NFFT, 1 / FS)
_BAND = (_F >= HR_BAND_HZ[0]) & (_F <= HR_BAND_HZ[1])
BPM_AXIS = _F[_BAND] * 60.0


@dataclass(frozen=True)
class Settings:
    window_sec: float = 8.0
    min_sec: float = 15.0         # earliest possible reading (seconds of usable signal)
    max_sec: float = 60.0         # give up after this much usable signal
    contrast: float = 1.5         # to finish early ("high" confidence)
    votes: float = 0.8
    run: int = 3                  # checks in a row, all within 5 BPM of the newest
    final_contrast: float = 1.15  # to accept the full-length total ("medium" confidence)
    final_votes: float = 0.35
    max_gap_sec: float = 0.5      # a longer hole in the frames splits the recording


@dataclass
class Evidence:
    """State of the evidence at one moment."""
    bpm: float
    contrast: float
    votes: float
    seconds: float                                   # usable signal so far
    window_bpms: np.ndarray = field(repr=False)      # each window's own peak (oldest first)
    spectrum: np.ndarray = field(repr=False)         # averaged spectrum on BPM_AXIS, peak = 1
    pulse: np.ndarray = field(repr=False)            # last seconds of the filtered pulse, for display


@dataclass
class Reading:
    bpm: float | None
    confidence: str                                  # "high" | "medium" | "none"
    evidence: Evidence | None


def pos_signal(rgb: np.ndarray, fs: float = FS, window_sec: float = 1.6) -> np.ndarray:
    """Same result as pos.pos_bvp, computed for all sub-windows at once (about 20x faster)."""
    rgb = np.asarray(rgb, float)
    n, win = len(rgb), int(np.ceil(window_sec * fs))
    out = np.zeros(n)
    if n < win:
        return out
    blocks = np.lib.stride_tricks.sliding_window_view(rgb, win, axis=0)          # (m, 3, win)
    cn = blocks / np.maximum(blocks.mean(-1, keepdims=True), 1e-9)
    s1 = cn[:, 1] - cn[:, 2]
    s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    std2 = s2.std(-1)
    alpha = np.where(std2 > 1e-12, s1.std(-1) / np.maximum(std2, 1e-12), 0.0)
    h = s1 + alpha[:, None] * s2
    h -= h.mean(-1, keepdims=True)
    for k in range(win):
        out[k:k + len(h)] += h[:, k]
    return out


def window_spectrum(pulse: np.ndarray) -> np.ndarray:
    """Spectrum of one window in the heart-rate band, scaled to the same total, square-rooted."""
    p = np.abs(np.fft.rfft((pulse - pulse.mean()) * np.hanning(len(pulse)), NFFT)[_BAND]) ** 2
    return np.sqrt(p / max(p.sum(), 1e-20))


def weigh(spectra: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """(regions, windows, bins) -> bpm, contrast, votes, window peaks, average spectrum."""
    avg = spectra.mean((0, 1))
    i = int(avg.argmax())
    bpm = float(BPM_AXIS[i])
    far = np.abs(BPM_AXIS - bpm) > 12
    rest = np.where(far, avg, 0.0)
    peak = (rest[1:-1] >= rest[:-2]) & (rest[1:-1] >= rest[2:]) & far[1:-1]
    second = rest[1:-1][peak].max() if peak.any() else rest.max()
    own = BPM_AXIS[spectra.mean(0).argmax(-1)]
    return bpm, float(avg[i] / max(second, 1e-12)), float(np.mean(np.abs(own - bpm) <= 8)), own, avg / avg[i]


class PulseAccumulator:
    """add() every frame's skin colours, check() about once a second."""

    LEAD = 3.0                                       # extra seconds before each window, so filters settle

    def __init__(self, settings: Settings = Settings()):
        self.s = settings
        self._t: deque[float] = deque()              # current unbroken stretch, newest window only
        self._rgb: deque[np.ndarray] = deque()       # (regions, 3) per frame
        self._start: float | None = None             # when the current stretch began
        self._spectra: list[np.ndarray] = []         # (regions, bins) per window
        self._counted_to: float | None = None        # usable signal has been counted up to here
        self._recent: list[Evidence] = []
        self._pulse = np.zeros(0)
        self.seconds = 0.0                           # usable signal so far
        self.latest: Evidence | None = None

    def add(self, t: float, rgb: Mapping[str, np.ndarray]) -> None:
        row = np.stack([np.asarray(rgb.get(r, np.full(3, np.nan)), float) for r in REGIONS])
        if not (np.isfinite(row).all() and (row > 0).all()) or (self._t and t <= self._t[-1]):
            return
        if not self._t or t - self._t[-1] > self.s.max_gap_sec:      # a hole: start a new stretch, keep the evidence
            self._t.clear()
            self._rgb.clear()
            self._start = t
        self._t.append(float(t))
        self._rgb.append(row)
        while t - self._t[0] > self.s.window_sec + self.LEAD:
            self._t.popleft()
            self._rgb.popleft()

    @property
    def pending(self) -> float:
        """Seconds in the current unbroken stretch (it counts once it fills a window)."""
        return self._t[-1] - self._start if self._t else 0.0

    def _add_window(self) -> bool:
        n = int(self.s.window_sec * FS)
        if self.pending < self.s.window_sec + 1 / FS or (self._counted_to is not None
                                                         and self._t[-1] - self._counted_to < 0.5):
            return False
        x = np.stack(self._rgb)
        _, u = resample_uniform(np.array(self._t), x.reshape(len(x), -1), FS)
        if len(u) < n:
            return False
        pulses = [bandpass(detrend(pos_signal(u[:, 3 * r:3 * r + 3])), FS)[-n:] for r in range(len(REGIONS))]
        self._spectra.append(np.stack([window_spectrum(p) for p in pulses]))
        self._pulse = pulses[0]
        since = self._start if self._counted_to is None else max(self._start, self._counted_to)
        self.seconds += self._t[-1] - since
        self._counted_to = self._t[-1]
        return True

    def check(self) -> Reading | None:
        """Update the evidence. Returns a Reading once finished, else None (keep recording)."""
        if not self._add_window():
            return None
        s = self.s
        bpm, contrast, votes, own, avg = weigh(np.stack(self._spectra, axis=1))
        ev = self.latest = Evidence(bpm, contrast, votes, self.seconds, own, avg, self._pulse)
        self._recent = (self._recent + [ev])[-s.run:]
        if (len(self._recent) == s.run and all(e.seconds >= s.min_sec - 0.1 and e.contrast >= s.contrast
                                               and e.votes >= s.votes and abs(e.bpm - ev.bpm) <= 5
                                               for e in self._recent)):
            return Reading(ev.bpm, "high", ev)
        return self.finish() if ev.seconds >= s.max_sec - 0.1 else None

    def finish(self) -> Reading:
        """The answer if recording stops now without an early finish."""
        ev, s = self.latest, self.s
        if (ev is not None and ev.seconds >= s.max_sec - 1 and ev.contrast >= s.final_contrast
                and ev.votes >= s.final_votes):
            return Reading(ev.bpm, "medium", ev)
        return Reading(None, "none", ev)


def measure_trace(t: Iterable[float], rgb: Mapping[str, np.ndarray], settings: Settings = Settings()) -> tuple[Reading, float]:
    """Offline: play a recorded colour trace through the same rule. Returns (reading, time it was given)."""
    acc, last = PulseAccumulator(settings), None
    for i, ti in enumerate(t):
        acc.add(ti, {r: rgb[r][i] for r in REGIONS})
        last = ti if last is None else last
        if ti - last >= 1.0:
            last = ti
            done = acc.check()
            if done:
                return done, float(ti - t[0])
    return acc.finish(), float(t[-1] - t[0])
