"""Heart-rate tuning on the tune half, then one report on the test half.

    python -m eval.tune_hr --stage tune     # scores all candidates on tune patients, freezes the best
    python -m eval.tune_hr --stage test     # frozen choice vs live defaults on test patients (+ UBFC)

Split: eval/splits/hr_split.json (by patient; recordings with a broken
reference are not scored). Selection rule, fixed before any results:
maximise the share of 30 s measurement attempts that give a result within
5 BPM ("useful %": being right AND answering). Candidates are enumerated
with the live defaults first, so a tie keeps what's closest to them.

Candidates (all on cached traces, see eval/replay.py):
    method   POS | CHROM
    window   10 | 15 | 20 s
    skin     filter on | off
    regions  live (forehead, cheeks, all) | live + face oval | face oval only | 'all' only
    gates    SNR >= 3.5 dB, optionally + another region within 5 BPM
    smooth   none | median of last 5 passing estimates
    show     every measurement result | only high/medium confidence (else "retry")
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from eval.replay import LIVE, LIVE_REGIONS, Core, Policy, apply_policy, measurements, region_results, score

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "eval" / "splits" / "hr_split.json"
CHOICE = ROOT / "eval" / "splits" / "hr_choice.json"
ROUND1 = ROOT / "eval" / "splits" / "hr_choice_round1.json"   # current live default ("tuned" profile)

CORES = [Core(m, w, s) for m in ("pos", "chrom") for w in (10.0, 15.0, 20.0) for s in (True, False)]
REGION_SETS = {"live": LIVE_REGIONS + ("all",), "live+face": LIVE_REGIONS + ("all", "face"),
               "face": ("face",), "all": ("all",)}
SHOW = {"all results": ("high", "medium", "low"), "high/medium only": ("high", "medium")}


def recordings(stage: str) -> list[tuple[str, str]]:
    from eval.datasets.mcd import MCD
    sp = json.loads(SPLIT.read_text())
    pats = set(sp["tune_patients"] if stage == "tune" else sp["test_patients"])
    recs = [("mcd_rppg", r) for r in MCD().subject_ids() if r.split("_")[0] in pats
            and r not in sp["excluded_bad_reference"]]
    if stage == "test":
        recs += [tuple(x.split("/")) for x in sp["test_other"]]
    return recs


def _rr(job):
    d, r, core = job
    return (d, r, core), region_results(d, r, core)


def compute(recs, cores, workers):
    jobs = [(d, r, c) for c in cores for d, r in recs]
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_rr, jobs, chunksize=2))


def evaluate(rrs, recs, core, policy, show):
    per = []
    for d, r in recs:
        rr = rrs[(d, r, core)]
        bpm, ok = apply_policy(rr, policy)
        per.append((rr, bpm, ok, measurements(rr, bpm, ok, core.window)))
    return score(per, SHOW[show])


def load_choice(path: Path):
    ch = json.loads(path.read_text())
    return ch, Core(**ch["core"]), Policy(**{**ch["policy"], "regions": tuple(ch["policy"]["regions"])})


def describe(core, rset, policy, show):
    return (f"{core.method.upper()}, {core.window:g} s, skin {'on' if core.skin else 'off'}, regions {rset}, "
            f"{'agreement gate, ' if policy.agreement else ''}{'smoothed, ' if policy.smooth else ''}show {show}")


def tune(workers: int) -> None:
    recs = recordings("tune")
    print(f"tune: {len(recs)} recordings, {len(CORES)} core settings", flush=True)
    rrs = compute(recs, CORES, workers)
    rows = []
    for core, (rset, regions), agree, smooth, show in itertools.product(
            CORES, REGION_SETS.items(), (False, True), (False, True), SHOW):
        pol = Policy(regions=regions, agreement=agree, smooth=smooth)
        rows.append(dict(core=core, rset=rset, policy=pol, show=show, **evaluate(rrs, recs, core, pol, show)))
    live = next(r for r in rows if r["core"] == LIVE[0] and r["policy"] == LIVE[1] and r["show"] == "all results")
    best = max(rows, key=lambda r: r["useful_pct"])            # first max wins = closest to defaults
    rows_sorted = sorted(rows, key=lambda r: -r["useful_pct"])
    CHOICE.write_text(json.dumps(dict(core=asdict(best["core"]), regions=best["rset"],
                                      policy=asdict(best["policy"]), show=best["show"],
                                      tune_useful_pct=round(best["useful_pct"], 1),
                                      n_candidates=len(rows)), indent=1))
    cols = ["useful_pct", "shown_pct", "w5_shown", "meas_mae", "coverage", "mae_gated", "w5_gated"]
    lines = ["| rank | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated | per-sec ≤5 gated % |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda r: " | ".join(f"{r[c]:.1f}" for c in cols)
    for i, r in enumerate(rows_sorted[:12], 1):
        lines.append(f"| {i} | {describe(r['core'], r['rset'], r['policy'], r['show'])} | {fmt(r)} |")
    lines.append(f"| {rows_sorted.index(live) + 1} | **legacy / old defaults** ({describe(live['core'], 'live', live['policy'], live['show'])}) | {fmt(live)} |")
    if ROUND1.exists():
        _, c1, p1 = load_choice(ROUND1)
        r1 = next(r for r in rows if r["core"] == c1 and r["policy"] == p1 and r["show"] == json.loads(ROUND1.read_text())["show"])
        lines.append(f"| {rows_sorted.index(r1) + 1} | **round-1 choice = current live default** | {fmt(r1)} |")
    # one-factor views around the live defaults, to see what each knob does
    def one(**chg):
        c = Core(**{**asdict(LIVE[0]), **{k: v for k, v in chg.items() if k in ('method', 'window', 'skin')}})
        rs = chg.get("rset", "live")
        p = Policy(regions=REGION_SETS[rs], agreement=chg.get("agreement", False), smooth=chg.get("smooth", False))
        sh = chg.get("show", "all results")
        return next(r for r in rows if r["core"] == c and r["policy"] == p and r["show"] == sh)
    knobs = [("CHROM instead of POS", dict(method="chrom")), ("15 s window", dict(window=15.0)),
             ("20 s window", dict(window=20.0)), ("skin filter off", dict(skin=False)),
             ("+ face oval region", dict(rset="live+face")), ("face oval only", dict(rset="face")),
             ("agreement gate", dict(agreement=True)), ("smoothing", dict(smooth=True)),
             ("show high/medium only", dict(show="high/medium only"))]
    k_lines = ["| change from legacy settings (one at a time) | useful % | shown % | ≤5 BPM of shown % |", "|---|---|---|---|",
               f"| (none) | {live['useful_pct']:.1f} | {live['shown_pct']:.1f} | {live['w5_shown']:.1f} |"]
    for name, chg in knobs:
        r = one(**chg)
        k_lines.append(f"| {name} | {r['useful_pct']:.1f} | {r['shown_pct']:.1f} | {r['w5_shown']:.1f} |")
    out = ROOT / "results" / "hr_tuning_tune.md"
    out.write_text("\n".join([f"# Heart-rate tuning — TUNE half ({len(recs)} recordings, {len(rows)} candidates)", "",
                              "Selection: max useful % = 30 s measurements giving a result within 5 BPM / all measurements. "
                              "Tune-half numbers are optimistic (chosen on this data); see hr_tuning.md for the test half.", "",
                              "## Top 12 + legacy + current live default", ""] + lines + ["", "## One knob at a time", ""] + k_lines) + "\n")
    print("\n".join(lines[:8] + [lines[-1], ""] + k_lines))
    print(f"\nfrozen: {CHOICE.relative_to(ROOT)}")


def test(workers: int) -> None:
    if not CHOICE.exists():
        raise SystemExit("run --stage tune first: the test half is only scored with a frozen choice")
    ch, core, pol = load_choice(CHOICE)
    settings = [("legacy (old defaults)", LIVE[0], LIVE[1], "all results")]
    if ROUND1.exists():
        ch1, c1, p1 = load_choice(ROUND1)
        if (c1, p1, ch1["show"]) != (core, pol, ch["show"]):
            settings.append(("round-1 choice (current live default)", c1, p1, ch1["show"]))
            rlabel = "re-tuned (frozen)"
        else:
            rlabel = "re-tuned (frozen) = round-1 choice = current live default"
    settings.append((rlabel if ROUND1.exists() else "tuned (frozen)", core, pol, ch["show"]))
    recs = recordings("test")
    rrs = compute(recs, sorted({c for _, c, _, _ in settings}, key=str), workers)
    groups = {"MCD rest": [x for x in recs if x[1].endswith("before")],
              "MCD post-exercise": [x for x in recs if x[1].endswith("after")],
              "MCD all": [x for x in recs if x[0] == "mcd_rppg"], "UBFC (1 subject)": [x for x in recs if x[0] == "ubfc"]}
    lines = ["| test data | recordings | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated |",
             "|---|---|---|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        for name, c, p, sh in settings:
            s = evaluate(rrs, rs, c, p, sh)
            lines.append(f"| {g} | {len(rs)} | {name} | {s['useful_pct']:.1f} | {s['shown_pct']:.1f} | {s['w5_shown']:.1f} | "
                         f"{s['meas_mae']:.1f} | {s['coverage']:.1f} | {s['mae_gated']:.1f} |")
    # by true heart rate (mean reference of the recording), MCD only
    mcd = [x for x in recs if x[0] == "mcd_rppg"]
    mean_ref = {x: float(np.nanmean(rrs[(*x, LIVE[0])]["ref"])) for x in mcd}
    bins = {"≤ 90 BPM": (0, 90), "90–105": (90, 105), "> 105": (105, 1e9)}
    hr_lines = ["| reference HR (recording mean) | recordings (patients) | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % |",
                "|---|---|---|---|---|---|---|---|"]
    for b, (lo, hi) in bins.items():
        rs = [x for x in mcd if lo < mean_ref[x] <= hi]
        n_pat = len({x[1].split("_")[0] for x in rs})
        for name, c, p, sh in settings:
            s = evaluate(rrs, rs, c, p, sh)
            hr_lines.append(f"| {b} | {len(rs)} ({n_pat}) | {name} | {s['useful_pct']:.1f} | {s['shown_pct']:.1f} | "
                            f"{s['w5_shown']:.1f} | {s['meas_mae']:.1f} | {s['coverage']:.1f} |")
    md = [f"# Heart-rate tuning — TEST half (held out from tuning)", "",
          f"Frozen choice (picked on the tune half, {ch['n_candidates']} candidates): "
          f"{describe(core, ch['regions'], pol, ch['show'])}. Tune-half useful % was {ch['tune_useful_pct']}.", "",
          "useful % = 30 s measurements giving a result within 5 BPM, out of all measurements. "
          "M1 exit target: ≥ 80% of shown results within 5 BPM. "
          "per-sec coverage % = share of 1 s estimates that passed the quality gate (a reading was on screen).", ""] + lines + [
          "", "## Test half by true heart rate (MCD)", ""] + hr_lines
    (ROOT / "results" / "hr_tuning.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("tune", "test"), required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    tune(a.workers) if a.stage == "tune" else test(a.workers)


if __name__ == "__main__":
    main()
