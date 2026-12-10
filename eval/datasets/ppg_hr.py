"""Reference heart rate from a contact PPG waveform (when a dataset gives no HR values).

Steps: band-pass 0.7-3.5 Hz -> find systolic peaks (at least 0.28 s apart,
i.e. < 215 BPM) -> refine each peak time with a parabola through the 3 samples
around it (sub-sample timing matters at 30 Hz: one sample = 33 ms) ->
inter-beat intervals -> HR over a window = 60 / median interval.
The median ignores the odd missed or extra beat.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def ppg_peak_times(t: np.ndarray, ppg: np.ndarray) -> np.ndarray:
    """Times (s) of PPG systolic peaks. `t` may be slightly irregular."""
    t = np.asarray(t, float)
    ppg = np.asarray(ppg, float)
    fs = (len(t) - 1) / (t[-1] - t[0])
    tu = np.arange(t[0], t[-1], 1 / fs)
    x = np.interp(tu, t, ppg)
    sos = butter(2, [0.7, 3.5], btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, x - x.mean())
    prom = 0.3 * np.std(x)
    peaks, _ = find_peaks(x, distance=max(1, int(0.28 * fs)), prominence=prom)
    peaks = peaks[(peaks > 0) & (peaks < len(x) - 1)]
    a, b, c = x[peaks - 1], x[peaks], x[peaks + 1]
    denom = a - 2 * b + c
    offset = np.where(np.abs(denom) > 1e-12, 0.5 * (a - c) / denom, 0.0)
    return tu[peaks] + np.clip(offset, -0.5, 0.5) / fs


def hr_in_window(peak_times: np.ndarray, t_start: float, t_end: float, min_beats: int = 4) -> float:
    """HR (BPM) from the beats inside [t_start, t_end]; NaN if too few beats."""
    p = peak_times[(peak_times >= t_start) & (peak_times <= t_end)]
    if len(p) < min_beats:
        return float("nan")
    ibi = np.diff(p)
    ibi = ibi[(ibi > 0.28) & (ibi < 1.6)]          # 37-215 BPM
    return float(60.0 / np.median(ibi)) if len(ibi) >= min_beats - 1 else float("nan")


def hr_series(t: np.ndarray, ppg: np.ndarray, window: float = 10.0, step: float = 1.0):
    """(times, HR) every `step` s, each over the preceding `window` s."""
    peaks = ppg_peak_times(t, ppg)
    times = np.arange(t[0] + window, t[-1] + 1e-9, step)
    return times, np.array([hr_in_window(peaks, s - window, s) for s in times]), peaks
