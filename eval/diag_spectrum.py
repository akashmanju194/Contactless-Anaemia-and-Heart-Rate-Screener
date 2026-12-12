"""Diagnostic: is the pulse present in a video's face-colour signal at all?

    python -m eval.diag_spectrum 1287_before      # an MCD recording id

Runs the face tracker over the whole video, builds the POS pulse signal per
region over the full length (fine frequency resolution), and prints the top
spectral peaks plus the share of power within +-4 BPM of the reference HR.
Noise level for that share is ~6% (an 8 BPM slice of the 42-180 BPM band);
a clean video gives ~40-60%. If the share at the reference is at noise level,
the pulse is missing from the colour trace (a signal problem), rather than
present but out-ranked by another peak (a peak-picking problem).
"""
import sys

import numpy as np
from eval.datasets.mcd import MCD
from tracks.heart_rate.pipeline import HeartRatePipeline
from tracks.heart_rate.pos import pos_bvp
from tracks.heart_rate.spectral import resample_uniform, bandpass
from scipy.signal import welch
vid = sys.argv[1]
rec = MCD().load(vid)
ts, rgb = [], {}
with HeartRatePipeline(profile="legacy") as pipe:
    for t, frame in rec.frames():
        res = pipe.process(frame, t)
        if res.rois is not None:
            ts.append(t)
            for k, v in {**res.rois.roi_rgb, "all": res.rois.mean_rgb}.items():
                rgb.setdefault(k, []).append(v)
ts = np.array(ts); ref = np.nanmedian(rec.gt_hr)
print(f"{vid}: {len(ts)} face frames, median dt {np.median(np.diff(ts))*1000:.1f} ms, max gap {np.max(np.diff(ts))*1000:.0f} ms, ref HR {ref:.1f}")
for k, v in rgb.items():
    v = np.array(v, float)
    if v.ndim != 2 or np.isnan(v).mean() > 0.2:
        continue
    tu, vu = resample_uniform(ts, np.nan_to_num(v, nan=np.nanmean(v, 0)), 30.0)
    bvp = bandpass(pos_bvp(vu, 30.0), 30.0, (0.6, 4.0))
    f, p = welch(bvp, fs=30, nperseg=30 * 20); m = (f >= 0.7) & (f <= 3.0)
    bpm, pw = 60 * f[m], p[m] / p[m].sum()
    top = bpm[np.argsort(-pw)[:3]]
    at_ref = pw[np.abs(bpm - ref) <= 4].sum(); at_top = pw[np.abs(bpm - top[0]) <= 4].sum()
    print(f"  {k:12s} top peaks {np.round(top).astype(int).tolist()} | power within ±4 BPM of ref {100*at_ref:.1f}% vs of top peak {100*at_top:.1f}%")
# raw channel spectra (G channel, 'all' region): is there anything at ref?
v = np.array(rgb.get("all", next(iter(rgb.values()))), float)
tu, vu = resample_uniform(ts, np.nan_to_num(v, nan=np.nanmean(v, 0)), 30.0)
for ci, cn in enumerate("RGB"):
    x = bandpass(vu[:, ci] - vu[:, ci].mean(), 30.0, (0.6, 4.0)); f, p = welch(x, fs=30, nperseg=600); m = (f >= 0.7) & (f <= 3.0)
    print(f"  raw {cn} channel ('all'): top {np.round(60*f[m][np.argsort(-p[m])[:3]]).astype(int).tolist()}, power near ref {100*p[m][np.abs(60*f[m]-ref)<=4].sum()/p[m].sum():.1f}%")
