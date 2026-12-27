"""Filtering, heart-rate extraction and signal-quality (SNR) for a pulse signal."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

HR_BAND_HZ = (0.7, 3.0)  # 42-180 BPM: the range of plausible resting/active heart rates


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Webcams don't deliver frames at perfectly even intervals.

    FFTs and filters assume even spacing, so linearly interpolate each
    column of `x` onto a uniform time grid at `fs` Hz.
    """
    t = np.asarray(t, dtype=np.float64)
    t_uniform = np.arange(t[0], t[-1], 1.0 / fs)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return t_uniform, np.interp(t_uniform, t, x)
    cols = [np.interp(t_uniform, t, x[:, i]) for i in range(x.shape[1])]
    return t_uniform, np.stack(cols, axis=1)


def bandpass(x: np.ndarray, fs: float, band: tuple[float, float] = HR_BAND_HZ,
             order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass.

    Keeps only frequencies a heartbeat can have. `sosfiltfilt` runs the
    filter forwards and backwards, so the waveform isn't shifted in time.
    """
    return signal.sosfiltfilt(_design(order, tuple(band), fs), x)


@lru_cache(maxsize=16)
def _design(order: int, band: tuple[float, float], fs: float) -> np.ndarray:
    return signal.butter(order, band, btype="bandpass", fs=fs, output="sos")


@dataclass
class SpectrumResult:
    bpm: float           # heart rate at the spectral peak
    snr_db: float        # signal-quality score
    freqs: np.ndarray    # Hz, restricted to the HR band
    power: np.ndarray    # power spectrum on `freqs`


def estimate_hr(x: np.ndarray, fs: float, band: tuple[float, float] = HR_BAND_HZ,
                nfft: int = 4096, snr_halfwidth_hz: float | None = None) -> SpectrumResult:
    """FFT peak -> BPM, plus an SNR score.

    * A Hann window reduces spectral leakage from the window edges.
    * Zero-padding to `nfft` only interpolates the spectrum (a smoother
      curve to find the peak on). True resolution is still 1/T = 0.1 Hz
      = 6 BPM for a 10 s window.
    * SNR (after de Haan & Jeanne, 2013): power near the peak and near its
      first harmonic, divided by all other power in the band, in dB.
      A clean pulse puts most power at f0 (and 2*f0); noise spreads it out.
    * "Near" = +/- 2/T Hz by default (0.2 Hz for 10 s). That is the half-width
      of the Hann window's main lobe: a perfect sinusoid's energy is spread
      over that range, so a narrower band would count part of the pulse as noise.
    """
    x = np.asarray(x, dtype=np.float64)
    if snr_halfwidth_hz is None:
        snr_halfwidth_hz = 2.0 * fs / len(x)
    x = x - x.mean()
    spec = np.fft.rfft(x * np.hanning(len(x)), n=max(nfft, len(x)))
    freqs = np.fft.rfftfreq(max(nfft, len(x)), d=1.0 / fs)
    power = np.abs(spec) ** 2

    in_band = (freqs >= band[0]) & (freqs <= band[1])
    f_band, p_band = freqs[in_band], power[in_band]
    f0 = f_band[np.argmax(p_band)]

    signal_mask = np.abs(f_band - f0) <= snr_halfwidth_hz
    signal_mask |= np.abs(f_band - 2 * f0) <= snr_halfwidth_hz
    p_signal = p_band[signal_mask].sum()
    p_noise = p_band[~signal_mask].sum()
    snr_db = 10 * np.log10(p_signal / p_noise) if p_noise > 0 else np.inf

    return SpectrumResult(bpm=float(f0 * 60.0), snr_db=float(snr_db),
                          freqs=f_band, power=p_band)
