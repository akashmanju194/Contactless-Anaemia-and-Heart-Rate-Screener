"""Replay the heart-rate estimator on cached face-colour traces (eval/trace_cache.py).

Two stages:
1. region_results(): for one recording and one (method, window, skin filter),
   run the estimator's per-region maths on the same once-per-second schedule
   as the live pipeline, and keep every region's BPM and SNR per estimate.
   This is the slow part (seconds per video); results are cached.
2. apply_policy(): choose what the user would see from those per-region
   results: which regions compete (best SNR wins), the SNR gate, an optional
   agreement gate (another region within 5 BPM) and optional smoothing
   (median of the last 5 passing estimates). Cheap, so many policies can
   be compared without recomputing.

Measurement mode (30 s -> one BPM + confidence) is computed from the
per-second outputs exactly as tracks/heart_rate/measurement.py does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eval.trace_cache import trace_path
from tracks.heart_rate.estimator import HeartRateEstimator
from tracks.heart_rate.measurement import MEASUREMENT_SEC, combine
from tracks.heart_rate.pipeline import FACE_LOST_RESET_SEC

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "eval" / "recordings" / "replay_cache"
LIVE_REGIONS = ("forehead", "left_cheek", "right_cheek")
ALL_REGIONS = LIVE_REGIONS + ("all", "face")


@dataclass(frozen=True)
class Core:
    method: str = "pos"      # "pos" | "chrom"
    window: float = 10.0     # seconds
    skin: bool = True        # skin filter on/off


@dataclass(frozen=True)
class Policy:
    regions: tuple[str, ...] = LIVE_REGIONS + ("all",)
    snr_db: float = 3.5
    agreement: bool = False  # also require another region within 5 BPM
    smooth: bool = False     # median of the last 5 passing estimates


LIVE = (Core(), Policy())


def _region_samples(tr, skin: bool):
    k = "skin" if skin else "plain"
    rgb = {r: tr[f"{r}_{k}"] for r in LIVE_REGIONS + ("face",)}
    n = np.stack([tr[f"{r}_n_{k}"] for r in LIVE_REGIONS], axis=1)
    stacked = np.stack([rgb[r] for r in LIVE_REGIONS], axis=1)            # (N, 3 regions, 3)
    w = np.where(np.isfinite(stacked).all(2), n, 0)
    tot = w.sum(1, keepdims=True)
    rgb["all"] = np.where(tot > 0, np.nansum(stacked * w[..., None], 1) / np.maximum(tot, 1), np.nan)
    return rgb


def region_results(dataset: str, rec_id: str, core: Core, rec=None) -> dict:
    """Per-estimate times, reference HR, and BPM/SNR of every region."""
    tag = f"{dataset}__{rec_id}__{core.method}_w{core.window:g}_{'skin' if core.skin else 'plain'}.npz"
    cached = CACHE / tag
    if rec is None and dataset != "live":
        from eval.datasets import DATASETS
        rec = DATASETS[dataset]().load(rec_id)
    if cached.exists():
        z = np.load(cached)
        return _with_reference({k: z[k] for k in z.files}, rec, core.window)
    tr = np.load(trace_path(dataset, rec_id))
    t = tr["t"]
    rgb = _region_samples(tr, core.skin)
    face = np.isfinite(tr["forehead_plain"]).all(1)
    est = HeartRateEstimator(window_sec=core.window, method=core.method)
    times, bpm, snr = [], [], []
    last_update, last_face = None, None
    for i, ti in enumerate(t):
        if not face[i]:
            if last_face is not None and ti - last_face > FACE_LOST_RESET_SEC:
                est.reset()
                last_face = None
        else:
            last_face = ti
            est.add_sample(ti, {r: rgb[r][i] for r in ALL_REGIONS})
        if last_update is None:
            last_update = ti
        elif ti - last_update >= 1.0:
            last_update = ti
            if not est.ready():
                continue
            tt = np.fromiter(est._t, dtype=np.float64)
            row_b, row_s = [], []
            for r in ALL_REGIONS:
                x = np.stack([s.get(r, np.full(3, np.nan)) for s in est._rgb])
                res = est._region_estimate(tt, x)
                row_b.append(res[0].bpm if res else np.nan)
                row_s.append(res[0].snr_db if res else -np.inf)
            times.append(ti)
            bpm.append(row_b)
            snr.append(row_s)
    out = dict(t=np.array(times), bpm=np.array(bpm).reshape(-1, len(ALL_REGIONS)),
               snr=np.array(snr).reshape(-1, len(ALL_REGIONS)), t_end=np.array(t[-1]))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cached, **out)
    return _with_reference(out, rec, core.window)


def _with_reference(out: dict, rec, window: float) -> dict:
    """Reference HR is recomputed every time (never cached), so a fix to the
    reference can't be hidden by stale cached values."""
    out = {k: v for k, v in out.items() if k not in ("ref", "meas_ref")}
    if rec is None:
        return out
    out["ref"] = np.array([rec.reference_hr(ti - window, ti) for ti in out["t"]])
    out["meas_ref"] = np.array([rec.reference_hr(s, s + MEASUREMENT_SEC)
                                for s in np.arange(0, float(out["t_end"]) + 0.5 - MEASUREMENT_SEC, MEASUREMENT_SEC)])
    return out


def apply_policy(rr: dict, policy: Policy) -> tuple[np.ndarray, np.ndarray]:
    """Shown BPM and reliable flag per estimate."""
    idx = [ALL_REGIONS.index(r) for r in policy.regions]
    b, s = rr["bpm"][:, idx], rr["snr"][:, idx]
    if len(b) == 0:
        return np.array([]), np.array([], bool)
    best = np.argmax(s, axis=1)
    rows = np.arange(len(b))
    bpm, snr = b[rows, best], s[rows, best]
    ok = snr >= policy.snr_db
    if policy.agreement:
        others = np.abs(b - bpm[:, None]) <= 5
        others[rows, best] = False
        ok &= others.any(axis=1)
    if policy.smooth:
        sm, sok = bpm.copy(), ok.copy()
        for i in range(len(bpm)):
            recent = bpm[max(0, i - 4):i + 1][ok[max(0, i - 4):i + 1]]
            sok[i] = len(recent) >= 3
            if sok[i]:
                sm[i] = np.median(recent)
        bpm, ok = sm, sok
    return bpm, ok


def measurements(rr: dict, bpm: np.ndarray, ok: np.ndarray, window: float) -> list[dict]:
    out = []
    for k, ref in enumerate(rr["meas_ref"]):
        s = k * MEASUREMENT_SEC
        sel = (rr["t"] >= s + window - 0.5) & (rr["t"] <= s + MEASUREMENT_SEC + 0.5)
        m = combine(bpm[sel], ok[sel])
        out.append(dict(start=s, ref=float(ref), bpm=m.bpm, confidence=m.confidence,
                        err=(m.bpm - ref) if m.bpm is not None and np.isfinite(ref) else None))
    return out


def score(per_video: list[tuple[dict, np.ndarray, np.ndarray, list[dict]]], show=("high", "medium", "low")) -> dict:
    """Pool per-second and measurement-mode metrics over recordings."""
    err, rel, meas = [], [], []
    for rr, bpm, ok, ms in per_video:
        fin = np.isfinite(rr["ref"])
        err.append((bpm - rr["ref"])[fin])
        rel.append(ok[fin])
        meas += [m for m in ms if np.isfinite(m["ref"])]
    err, rel = np.concatenate(err), np.concatenate(rel)
    shown = [m for m in meas if m["confidence"] in show and m["err"] is not None]
    e = np.array([m["err"] for m in shown], float)
    good = int((np.abs(e) <= 5).sum())
    return dict(n_est=len(err), coverage=100 * rel.mean(),
                mae_gated=np.abs(err[rel]).mean() if rel.any() else np.nan,
                w5_gated=100 * (np.abs(err[rel]) <= 5).mean() if rel.any() else np.nan,
                n_meas=len(meas), shown_pct=100 * len(shown) / max(len(meas), 1),
                w5_shown=100 * good / max(len(shown), 1), useful_pct=100 * good / max(len(meas), 1),
                meas_mae=np.abs(e).mean() if len(e) else np.nan)
