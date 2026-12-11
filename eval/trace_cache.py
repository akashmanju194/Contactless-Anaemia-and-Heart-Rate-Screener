"""Record per-frame face-colour traces once, so settings can be tuned fast.

    python -m eval.trace_cache                 # all MCD + UBFC videos, 6 in parallel

Face tracking is the slow part (~2.5 min per 3-min video). The heart-rate
settings we want to tune (window length, region choice, skin filter,
POS vs CHROM, smoothing) only need each frame's mean colour per region.
So we track every video once and save, per frame:
    t                       frame time (s)
    <region>_skin, _plain   mean R,G,B with / without the skin filter (NaN = no face)
    <region>_n_skin, _n_plain   pixels used
for regions forehead, left_cheek, right_cheek (as in the live app) and
face (whole face oval, an extra candidate). eval/replay.py replays the
estimator on these traces; with the live settings it reproduces the
pipeline's estimates.

Saved to eval/recordings/traces/<dataset>__<id>.npz (gitignored: derived
from videos of real people).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "recordings" / "traces"
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def trace_path(dataset: str, rec_id: str) -> Path:
    return OUT / f"{dataset}__{rec_id}.npz"


def record(dataset: str, rec_id: str) -> str:
    import cv2
    import mediapipe as mp

    from eval.datasets import DATASETS
    from tracks.heart_rate.roi import (ROI_LANDMARKS, ROI_SHRINK, FaceROITracker, _pixels_in_polygon,
                                       _plain_mean, _shrunk_hull, _skin_mean)

    out = trace_path(dataset, rec_id)
    if out.exists():
        return f"{dataset}/{rec_id}: cached"
    regions = {**ROI_LANDMARKS, "face": FACE_OVAL}
    rec = DATASETS[dataset]().load(rec_id)
    cols: dict[str, list] = {"t": []}
    for name in regions:
        for k in ("skin", "plain"):
            cols[f"{name}_{k}"], cols[f"{name}_n_{k}"] = [], []
    nan3 = np.full(3, np.nan)
    with FaceROITracker() as tracker:
        last = -1
        for t, frame in rec.frames():
            ts = max(int(t * 1000), last + 1)
            last = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = tracker._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            cols["t"].append(t)
            if not res.face_landmarks:
                for name in regions:
                    for k in ("skin", "plain"):
                        cols[f"{name}_{k}"].append(nan3)
                        cols[f"{name}_n_{k}"].append(0)
                continue
            h, w = frame.shape[:2]
            pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
            for name, idx in regions.items():
                px = _pixels_in_polygon(rgb, _shrunk_hull(pts[idx], ROI_SHRINK if name != "face" else 0.95))
                for k, fn in (("skin", _skin_mean), ("plain", _plain_mean)):
                    m, n = fn(px)
                    cols[f"{name}_{k}"].append(m)
                    cols[f"{name}_n_{k}"].append(n)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})
    return f"{dataset}/{rec_id}: {len(cols['t'])} frames"


def main() -> None:
    from eval.datasets import DATASETS

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ubfc", "mcd_rppg"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    jobs = [(d, i) for d in args.datasets for i in DATASETS[d]().subject_ids()]
    print(f"{len(jobs)} videos", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(record, d, i) for d, i in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {f.result()}", flush=True)


if __name__ == "__main__":
    main()
