"""Old 30 s rule vs adding up evidence (tracks/heart_rate/accumulate.py), on the same recordings.

    python -m eval.accumulate_hr                 # test patients -> results/hr_accumulate.md
    python -m eval.accumulate_hr --stage tune    # the patients the settings were picked on (prints only)

Every recording is started afresh every 30 s; each start is one attempt of up to 60 s of usable signal.
Old rule: 30 s, and if it says "Please retry", one more 30 s (the same total time budget).

Conditions. The study camera is cleaner than a laptop webcam, so the traces are also spoiled:
    noise       random noise on each frame's mean colours (share of the mean; half as much for the
                large regions, which average more pixels)
    15 fps      every other frame dropped and 10 ms timing jitter (a webcam in dimmer light)
    look away   the face is missing for 2 s, 12 s into the attempt
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eval.replay import LIVE_REGIONS, _region_samples
from eval.trace_cache import trace_path
from eval.tune_hr import recordings
import tracks.heart_rate.estimator as estimator_module
from tracks.heart_rate.accumulate import measure_trace, pos_signal
from tracks.heart_rate.estimator import HeartRateEstimator
from tracks.heart_rate.measurement import combine
from tracks.heart_rate.pipeline import FACE_LOST_RESET_SEC

estimator_module.pos_bvp = pos_signal     # same numbers, faster (checked in tests/test_accumulate.py)

ROOT = Path(__file__).resolve().parents[1]
ALL = LIVE_REGIONS + ("all", "face")
CONDITIONS = {"study camera, as recorded": {}, "light noise (0.4%)": dict(noise=.004),
              "webcam-like noise (1%)": dict(noise=.01), "heavy noise (2%)": dict(noise=.02),
              "15 fps with jitter": dict(half=True), "looks away for 2 s": dict(away=True),
              "1% noise + 15 fps + looks away": dict(noise=.01, half=True, away=True)}


def spoil(t, rgb, rng, noise=0.0, half=False, away=False):
    keep = np.ones(len(t), bool)
    if half:
        keep[1::2] = False
    t2 = t[keep] + (rng.normal(0, .010, keep.sum()) if half else 0)
    t2 = np.maximum.accumulate(t2) + np.arange(len(t2)) * 1e-6
    out = {}
    for r, x in rgb.items():
        x = x[keep].copy()
        if noise:
            x += rng.normal(size=x.shape) * noise * (.5 if r in ("all", "face") else 1) * np.nanmean(x, 0)
        if away:
            x[(t2 - t2[0] >= 12) & (t2 - t2[0] < 14)] = np.nan
        out[r] = x
    return t2, out


def old_rule(t, rgb):
    """The rule in app/screener.py before 27 December 2026: ten-second windows, one per second, each judged
    alone. Same steps as HeartRateEstimator.estimate(), on arrays (tests/test_accumulate.py compares them)."""
    est = HeartRateEstimator(agreement_bpm=5.0)
    bpms, ok, last, begin, face_t = [], [], t[0], t[0], None
    seen = np.isfinite(rgb["all"]).all(1)
    for i, ti in enumerate(t):
        if seen[i]:
            if face_t is None:
                begin = ti
            face_t = ti
        elif face_t is not None and ti - face_t > FACE_LOST_RESET_SEC:
            face_t = None
        if ti - last < 1.0:
            continue
        last = ti
        w = np.flatnonzero(seen & (t >= max(begin, (face_t or ti) - est.window_sec)) & (t <= ti))
        if face_t is None or len(w) < 2 or t[w[-1]] - t[w[0]] < 0.95 * est.window_sec:
            continue
        got = [r for r in (est._region_estimate(t[w], rgb[k][w]) for k in ALL) if r is not None]
        if not got:
            continue
        best = max(range(len(got)), key=lambda k: got[k][0].snr_db)
        f = got[best][0]
        bpms.append(f.bpm)
        ok.append(f.snr_db >= est.snr_threshold_db and any(abs(g[0].bpm - f.bpm) <= 5 for k, g in enumerate(got) if k != best))
    m = combine(bpms, ok)
    return (m.bpm if m.confidence in ("high", "medium") else None), (np.mean(ok) if ok else 0.0)


def job(a):
    dataset, rec_id = a
    from eval.datasets import DATASETS
    rec = DATASETS[dataset]().load(rec_id)
    tr = np.load(trace_path(dataset, rec_id))
    t, rgb = tr["t"], {r: v for r, v in _region_samples(tr, False).items() if r in ALL}
    rows = []
    for s in range(0, int(t[-1]) - 74, 30):
        sel = (t >= s) & (t <= s + 75)
        for c, (name, kw) in enumerate(CONDITIONS.items()):
            tt, x = spoil(t[sel], {r: v[sel] for r, v in rgb.items()}, np.random.default_rng([s, c, int(rec_id.split('_')[0]) if rec_id[0].isdigit() else 0]), **kw)
            m, took = measure_trace(tt, x)
            first = tt < s + 30.5
            o1, rate = old_rule(tt[first], {r: v[first] for r, v in x.items()})
            o2 = o1
            if o1 is None:
                again = (tt >= s + 30) & (tt < s + 60.5)
                o2, _ = old_rule(tt[again], {r: v[again] for r, v in x.items()})
            ref = rec.reference_hr(s, s + took)
            ref30, ref_b = rec.reference_hr(s, s + 30), rec.reference_hr(s if o1 is not None else s + 30, s + (30 if o1 is not None else 60))
            if np.isfinite([ref, ref30, ref_b]).all():
                rows.append(dict(rec=rec_id, cond=name, ref=ref30, took=took, conf=m.confidence, rate=rate,
                                 new=None if m.bpm is None else m.bpm - ref, old=None if o1 is None else o1 - ref30,
                                 old2=None if o2 is None else o2 - ref_b))
    return rows


def summary(rows, key):
    e = np.array([r[key] for r in rows if r[key] is not None], float)
    n, good = len(rows), int((np.abs(e) <= 5).sum())
    return (100 * len(e) / n, 100 * good / max(len(e), 1), 100 * good / n, float(np.abs(e).mean()) if len(e) else np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("tune", "test"), default="test")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    recs = [r for r in recordings(args.stage) if r[0] == "mcd_rppg"]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for part in ex.map(job, recs) for r in part]
    n = sum(r["cond"] == next(iter(CONDITIONS)) for r in rows)
    lines = ["# Heart rate: adding up evidence vs the old 30-second rule", "",
             f"MCD-rPPG {args.stage} patients, {len(recs)} recordings, {n} attempts per condition (a new attempt starts every 30 s). "
             "Settings were picked on the tune patients only. **Correct** = within 5 BPM of the finger sensor. "
             "The noise conditions are simulated on recorded colour traces; they are not webcam recordings.", "",
             "The old rule gives up at 30 s; \"old + retry\" allows it a second 30 s, the same time budget as the new rule.", "",
             "| condition | rule | gives a number | of those, correct | correct, all attempts | mean error (BPM) | mean time (s) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        R = [r for r in rows if r["cond"] == c]
        for key, label in (("old", "old"), ("old2", "old + retry"), ("new", "**new**")):
            s = summary(R, key)
            sec = {"old": 30.0, "old2": np.mean([30 if r["old"] is not None else 60 for r in R]), "new": np.mean([r["took"] for r in R])}[key]
            lines.append(f"| {c} | {label} | {s[0]:.0f}% | {s[1]:.0f}% | {s[2]:.0f}% | {s[3]:.1f} | {sec:.0f} |")
    lines += ["", "Share of single 10 s windows passing the old quality gate: "
              + ", ".join(f"{c} {100 * np.mean([r['rate'] for r in rows if r['cond'] == c]):.0f}%" for c in CONDITIONS)
              + ". Real sessions on this Mac's webcam (December, four sessions): 4-18%.", "",
              "## New rule by true heart rate and by confidence (study camera, as recorded)", "",
              "| group | attempts | gives a number | of those, correct | correct, all attempts |", "|---|---:|---:|---:|---:|"]
    R = [r for r in rows if r["cond"] == next(iter(CONDITIONS))]
    for name, f in (("up to 90 BPM", lambda r: r["ref"] <= 90), ("90 to 105", lambda r: 90 < r["ref"] <= 105),
                    ("above 105", lambda r: r["ref"] > 105), ("high confidence", lambda r: r["conf"] == "high"),
                    ("medium confidence", lambda r: r["conf"] == "medium")):
        g = [r for r in R if f(r)]
        if g:
            s = summary(g, "new")
            lines.append(f"| {name} | {len(g)} | {s[0]:.0f}% | {s[1]:.0f}% | {s[2]:.0f}% |")
    print("\n".join(lines))
    if args.stage == "test":
        (ROOT / "results" / "hr_accumulate.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
