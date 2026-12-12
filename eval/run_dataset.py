"""Run the heart-rate pipeline on a benchmark dataset and score it.

    python -m eval.run_dataset ubfc                      # all downloaded subjects
    python -m eval.run_dataset ubfc --subjects subject1 subject3
    python -m eval.run_dataset ubfc --window 15 --tag w15
    python -m eval.run_dataset ubfc --profile legacy --tag legacy

Each video goes through exactly the same HeartRatePipeline as the live app.
Every estimate (one per second, covering the last `window` seconds) is
compared with the mean oximeter HR over that same window.

Metrics (per video, and pooled over all estimates):
    coverage   % of estimates that passed the quality gate (a number was shown)
    MAE gated  mean |error| of the estimates that passed, BPM
    <=5 gated  % of passing estimates within 5 BPM
    MAE all    mean |error| of every estimate, ignoring the gate
Output: per-estimate CSV in eval/logs/ (local), summary CSV + Markdown in results/.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from pathlib import Path

import numpy as np

from eval.datasets import DATASETS
from tracks.heart_rate.pipeline import HeartRatePipeline
from tracks.heart_rate.profiles import DEFAULT_PROFILE, PROFILES, HRProfile, get_profile

ROOT = Path(__file__).resolve().parents[1]


def run_recording(rec, profile: HRProfile):
    rows = []
    n_frames = n_face = 0
    window = profile.window_sec
    with HeartRatePipeline(profile=profile) as pipe:
        for t, frame in rec.frames():
            res = pipe.process(frame, t)
            n_frames += 1
            n_face += res.rois is not None
            if res.updated and res.latest is not None:
                e = res.latest
                ref = rec.reference_hr(t - window, t)
                rows.append(dict(dataset=rec.dataset, subject=rec.subject_id, t=round(t, 3),
                                 ref_bpm=round(ref, 2), bpm=round(e.bpm, 2), err=round(e.bpm - ref, 2),
                                 snr_db=round(e.snr_db, 2), reliable=int(e.reliable), roi=e.roi))
    return rows, n_frames, n_face


def summarise(rows) -> dict:
    err = np.array([r["err"] for r in rows if np.isfinite(r["err"])])
    gated = np.array([r["err"] for r in rows if r["reliable"] and np.isfinite(r["err"])])
    n = len(rows)
    return dict(
        n_est=n,
        coverage_pct=round(100 * len(gated) / n, 1) if n else np.nan,
        mae_gated=round(float(np.abs(gated).mean()), 2) if len(gated) else np.nan,
        within5_gated_pct=round(100 * float((np.abs(gated) <= 5).mean()), 1) if len(gated) else np.nan,
        mae_all=round(float(np.abs(err).mean()), 2) if len(err) else np.nan,
        within5_all_pct=round(100 * float((np.abs(err) <= 5).mean()), 1) if len(err) else np.nan,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    ap.add_argument("--window", type=float, help="override the profile's window, s")
    ap.add_argument("--snr-threshold", type=float, help="override the profile's SNR gate, dB")
    ap.add_argument("--no-skin-filter", action="store_true")
    ap.add_argument("--tag", default="baseline", help="name for the output files")
    args = ap.parse_args()
    prof = get_profile(args.profile)
    prof = dataclasses.replace(prof, window_sec=args.window or prof.window_sec,
                               snr_threshold_db=prof.snr_threshold_db if args.snr_threshold is None
                               else args.snr_threshold,
                               skin_filter=prof.skin_filter and not args.no_skin_filter)

    ds = DATASETS[args.dataset]()
    subjects = args.subjects or ds.subject_ids()
    if not subjects:
        raise SystemExit(f"No complete subjects found in {ds.root}")

    all_rows, summary = [], []
    for s in subjects:
        rec = ds.load(s)
        t0 = time.time()
        rows, n_frames, n_face = run_recording(rec, prof)
        all_rows += rows
        sm = dict(subject=s, skin_tone=rec.skin_tone or "unlabelled",
                  duration_s=round(float(rec.gt_time[-1]), 1),
                  face_pct=round(100 * n_face / max(n_frames, 1), 1),
                  ref_bpm_mean=round(float(np.nanmean(rec.gt_hr)), 1), **summarise(rows))
        summary.append(sm)
        print(f"{s:10s} {n_frames:5d} frames in {time.time() - t0:5.1f}s | face {sm['face_pct']:5.1f}% | "
              f"ref {sm['ref_bpm_mean']:5.1f} | coverage {sm['coverage_pct']:5.1f}% | "
              f"MAE gated {sm['mae_gated']:6} | <=5 {sm['within5_gated_pct']:5}% | MAE all {sm['mae_all']}",
              flush=True)

    pooled = dict(subject="ALL (pooled)", skin_tone="", duration_s="", face_pct="", ref_bpm_mean="",
                  **summarise(all_rows))
    summary.append(pooled)
    print(f"\npooled: {pooled}")

    logs = ROOT / "eval" / "logs" / f"{args.dataset}_{args.tag}_estimates.csv"
    logs.parent.mkdir(parents=True, exist_ok=True)
    with logs.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)

    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    out_csv = res_dir / f"{args.dataset}_{args.tag}.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    cols = list(summary[0])
    md = [f"# {args.dataset} — {args.tag}",
          "",
          f"profile {prof.name}: window {prof.window_sec:g} s, SNR threshold {prof.snr_threshold_db:g} dB, "
          f"skin filter {'on' if prof.skin_filter else 'off'}, face region {'on' if prof.face_region else 'off'}, "
          f"agreement gate {prof.agreement_bpm or 'off'}, {len(subjects)} subjects",
          "",
          "| " + " | ".join(cols) + " |",
          "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in summary]
    (res_dir / f"{args.dataset}_{args.tag}.md").write_text("\n".join(md) + "\n")
    print(f"\nwrote {out_csv.relative_to(ROOT)}, results/{args.dataset}_{args.tag}.md, "
          f"{logs.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
