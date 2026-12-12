"""M1 baseline: run the heart-rate pipeline (live-app defaults, no tuning) on
every downloaded benchmark video and score it.

    python -m eval.m1_baseline                    # all datasets, 4 videos in parallel
    python -m eval.m1_baseline --datasets mcd_rppg --limit 2 --tag quick

Per second (live view): each estimate covers the last 10 s and is compared
with the reference HR over the same 10 s.
    coverage  % of estimates that passed the SNR gate (a number was shown)
    MAE / <=5 BPM, for passing estimates ("gated") and for all estimates
    mean SNR  dB, all estimates
Measurement mode: each video is cut into back-to-back 30 s measurements;
each gives one BPM + confidence (tracks/heart_rate/measurement.py), compared
with the reference HR over the same 30 s.

Diagnostics per video, to explain failures:
    face_pct      % of frames with a face
    face_px       skin pixels kept per frame (bigger face = more averaging)
    motion_p95    95th percentile of frame-to-frame face movement, % of face width
    bright        mean skin brightness (0-255);  bright_cv = its variation over time, %
    ref range     min-max reference HR (fast change = window lag)

Outputs: results/m1_baseline.csv (per video + pooled), results/m1_baseline.md,
results/m1_baseline_measurements.csv; per-second log in eval/logs/ (local).
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 10.0


def _condition(dataset: str, rec) -> str:
    step = rec.extra.get("step")
    if step == "before":
        return "rest"
    if step == "after":
        return "post-exercise"
    return "rest (game)" if dataset == "ubfc" else "n/a"


def run_one(dataset: str, rec_id: str) -> dict:
    from eval.datasets import DATASETS
    from tracks.heart_rate.measurement import MEASUREMENT_SEC, combine
    from tracks.heart_rate.pipeline import HeartRatePipeline

    rec = DATASETS[dataset]().load(rec_id)
    rows, n_frames, n_face = [], 0, 0
    motion, face_px, bright = [], [], []
    prev_c = None
    t_last = 0.0
    t0 = time.time()
    with HeartRatePipeline(profile="legacy") as pipe:  # the live defaults at M1 baseline time
        for t, frame in rec.frames():
            res = pipe.process(frame, t)
            n_frames += 1
            t_last = t
            if res.rois is not None:
                n_face += 1
                polys = res.rois.polygons
                c = np.mean(np.vstack(list(polys.values())), axis=0)
                width = np.linalg.norm(polys["left_cheek"].mean(0) - polys["right_cheek"].mean(0)) or 1.0
                if prev_c is not None:
                    motion.append(100 * np.linalg.norm(c - prev_c) / width)
                prev_c = c
                face_px.append(res.rois.pixel_count)
                bright.append(float(np.mean(res.rois.mean_rgb)))
            else:
                prev_c = None
            if res.updated and res.latest is not None:
                e = res.latest
                ref = rec.reference_hr(t - WINDOW, t)
                rows.append(dict(dataset=dataset, video=rec_id, t=round(t, 2), ref_bpm=round(ref, 2),
                                 bpm=round(e.bpm, 2), err=round(e.bpm - ref, 2), snr_db=round(e.snr_db, 2),
                                 reliable=int(e.reliable), roi=e.roi))

    meas = []
    s = 0.0
    while s + MEASUREMENT_SEC <= t_last + 0.5:
        seg = [r for r in rows if s + WINDOW - 0.5 <= r["t"] <= s + MEASUREMENT_SEC + 0.5]
        m = combine([r["bpm"] for r in seg], [bool(r["reliable"]) for r in seg])
        ref = rec.reference_hr(s, s + MEASUREMENT_SEC)
        meas.append(dict(dataset=dataset, video=rec_id, start_s=s, ref_bpm=round(ref, 2),
                         bpm=round(m.bpm, 2) if m.bpm is not None else "", confidence=m.confidence,
                         err=round(m.bpm - ref, 2) if m.bpm is not None and np.isfinite(ref) else "",
                         pass_rate=round(m.pass_rate, 2), mad=round(m.mad_bpm, 2)))
        s += MEASUREMENT_SEC

    refs = np.array([r["ref_bpm"] for r in rows], float)
    b = np.array(bright) if bright else np.array([np.nan])
    diag = dict(dataset=dataset, video=rec_id, condition=_condition(dataset, rec),
                duration_s=round(t_last, 1), frames=n_frames,
                face_pct=round(100 * n_face / max(n_frames, 1), 1),
                face_px=int(np.median(face_px)) if face_px else 0,
                motion_p95=round(float(np.percentile(motion, 95)), 2) if motion else np.nan,
                bright=round(float(np.nanmean(b)), 1),
                bright_cv=round(float(100 * np.nanstd(b) / np.nanmean(b)), 2),
                ref_min=round(float(np.nanmin(refs)), 1) if len(refs) else np.nan,
                ref_max=round(float(np.nanmax(refs)), 1) if len(refs) else np.nan,
                proc_s=round(time.time() - t0, 1))
    return dict(rows=rows, meas=meas, diag=diag)


def per_second_metrics(rows) -> dict:
    ok = [r for r in rows if np.isfinite(r["err"])]
    err = np.array([r["err"] for r in ok])
    gated = np.array([r["err"] for r in ok if r["reliable"]])
    snr = np.array([r["snr_db"] for r in rows])
    f = lambda x: round(float(x), 2)
    return dict(
        n_est=len(rows),
        coverage_pct=f(100 * np.mean([r["reliable"] for r in rows])) if rows else np.nan,
        mae_gated=f(np.abs(gated).mean()) if len(gated) else np.nan,
        within5_gated_pct=f(100 * (np.abs(gated) <= 5).mean()) if len(gated) else np.nan,
        mae_all=f(np.abs(err).mean()) if len(err) else np.nan,
        within5_all_pct=f(100 * (np.abs(err) <= 5).mean()) if len(err) else np.nan,
        mean_snr_db=f(snr.mean()) if len(snr) else np.nan,
    )


def measurement_metrics(meas) -> dict:
    got = [m for m in meas if m["confidence"] != "none" and m["err"] != ""]
    err = np.array([m["err"] for m in got], float)
    f = lambda x: round(float(x), 2)
    out = dict(n_meas=len(meas), meas_result_pct=f(100 * len(got) / len(meas)) if meas else np.nan,
               meas_mae=f(np.abs(err).mean()) if len(err) else np.nan,
               meas_within5_pct=f(100 * (np.abs(err) <= 5).mean()) if len(err) else np.nan)
    for c in ("high", "medium", "low"):
        e = np.array([m["err"] for m in got if m["confidence"] == c], float)
        out[f"n_{c}"] = len(e)
        out[f"mae_{c}"] = f(np.abs(e).mean()) if len(e) else np.nan
    return out


def _md_table(rows, cols) -> list[str]:
    fmt = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    return (["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            + ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows])


def main() -> None:
    from eval.datasets import DATASETS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=["ubfc", "mcd_rppg"])
    ap.add_argument("--limit", type=int, help="max recordings per dataset (for quick tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="m1_baseline")
    args = ap.parse_args()

    jobs = []
    for d in args.datasets:
        ids = DATASETS[d]().subject_ids()
        jobs += [(d, i) for i in ids[: args.limit] if args.limit] if args.limit else [(d, i) for i in ids]
    print(f"{len(jobs)} videos: " + ", ".join(f"{d}={sum(j[0] == d for j in jobs)}" for d in args.datasets), flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, d, i): (d, i) for d, i in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            v = {**r["diag"], **per_second_metrics(r["rows"])}
            print(f"[{k}/{len(jobs)}] {v['dataset']}/{v['video']:12s} {v['condition']:13s} "
                  f"cov {v['coverage_pct']:5.1f}% MAEg {v['mae_gated']} MAEall {v['mae_all']} "
                  f"SNR {v['mean_snr_db']:+.1f} ({v['proc_s']}s)", flush=True)
    results.sort(key=lambda r: (r["diag"]["dataset"], r["diag"]["video"]))

    all_rows = [x for r in results for x in r["rows"]]
    all_meas = [m for r in results for m in r["meas"]]
    videos = []
    for r in results:
        videos.append({**r["diag"], **per_second_metrics(r["rows"]), **measurement_metrics(r["meas"])})

    groups = []
    keys = sorted({(v["dataset"], v["condition"]) for v in videos})
    for d, c in keys + [(d, "all") for d in sorted({k[0] for k in keys})] + [("ALL", "all")]:
        sel = [r for r in results if (d == "ALL" or r["diag"]["dataset"] == d)
               and (c == "all" or r["diag"]["condition"] == c)]
        if not sel:
            continue
        groups.append(dict(dataset=d, condition=c, videos=len(sel),
                           **per_second_metrics([x for r in sel for x in r["rows"]]),
                           **measurement_metrics([m for r in sel for m in r["meas"]])))

    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    vid_cols = list(videos[0].keys())
    with (res_dir / f"{args.tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["level"] + list(dict.fromkeys(vid_cols + list(groups[0].keys()))))
        w.writeheader()
        for v in videos:
            w.writerow({"level": "video", **v})
        for g in groups:
            w.writerow({"level": "pooled", **g})
    with (res_dir / f"{args.tag}_measurements.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_meas[0].keys()))
        w.writeheader()
        w.writerows(all_meas)
    logs = ROOT / "eval" / "logs" / f"{args.tag}_estimates.csv"
    logs.parent.mkdir(parents=True, exist_ok=True)
    with logs.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    worst = sorted([v for v in videos if np.isfinite(v["mae_all"])], key=lambda v: -v["mae_all"])[:5]
    md = [f"# M1 baseline — heart rate on benchmark videos ({args.tag})", "",
          "Live-app default settings (10 s window, SNR gate 3.5 dB, skin filter, best-SNR region); "
          "nothing tuned. Per-second = live view; measurement = one result per 30 s.", "",
          "## Summary", ""]
    md += _md_table(groups, ["dataset", "condition", "videos", "n_est", "coverage_pct", "mae_gated",
                             "within5_gated_pct", "mae_all", "within5_all_pct", "mean_snr_db",
                             "n_meas", "meas_result_pct", "meas_mae", "meas_within5_pct",
                             "n_high", "mae_high", "n_medium", "mae_medium", "n_low", "mae_low"])
    md += ["", "## Worst 5 videos (by MAE of all per-second estimates)", ""]
    md += _md_table(worst, ["dataset", "video", "condition", "mae_all", "mae_gated", "coverage_pct",
                            "mean_snr_db", "face_px", "motion_p95", "bright", "bright_cv", "ref_min", "ref_max"])
    md += ["", "## Per video", ""]
    md += _md_table(videos, ["dataset", "video", "condition", "duration_s", "face_pct", "coverage_pct",
                             "mae_gated", "within5_gated_pct", "mae_all", "mean_snr_db",
                             "meas_result_pct", "meas_mae", "face_px", "motion_p95", "bright", "bright_cv"])
    (res_dir / f"{args.tag}.md").write_text("\n".join(md) + "\n")
    print(f"\nwrote results/{args.tag}.csv, .md, _measurements.csv and {logs.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
