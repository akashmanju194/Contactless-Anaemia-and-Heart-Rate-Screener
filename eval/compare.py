"""Compare a logged rPPG session against pulse-oximeter readings.

Easiest: type each oximeter reading into the app while it runs (digits, then
Enter). The reading is stored in the log next to the app's estimate. Then:

    python -m eval.compare eval/logs/hr_20261209_001840.csv

Alternative: a separate CSV of readings you wrote down, with clock times:

    time,bpm
    14:32:05,72

(full ISO timestamps like 2026-12-08T14:32:05 also work). Each reading is
matched to the nearest app estimate within --tolerance seconds:

    python -m eval.compare eval/logs/hr_....csv my_oximeter.csv
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np


def _parse_time(text: str, default_date) -> float:
    text = text.strip()
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        t = datetime.strptime(text, "%H:%M:%S").time()
        return datetime.combine(default_date, t).timestamp()


def _f(x: str | None) -> float:
    return float(x) if x not in (None, "") else np.nan


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def pairs_from_log(rows: list[dict]):
    """(ref, est, reliable) for every reference row typed into the app."""
    out = []
    for r in rows:
        if r.get("event") == "reference" and r.get("ref_bpm"):
            out.append((float(r["ref_bpm"]), _f(r["raw_bpm"]), r["reliable"] == "1"))
    return out


def pairs_from_separate_csv(rows: list[dict], oxi_path: Path, tolerance: float):
    est_rows = [r for r in rows if r.get("event", "estimate") == "estimate"]
    t_app = np.array([float(r["unix_time"]) for r in est_rows])
    bpm_app = np.array([_f(r["raw_bpm"]) for r in est_rows])
    reliable = np.array([r["reliable"] == "1" for r in est_rows])
    log_date = datetime.fromtimestamp(t_app[0]).date()
    out = []
    for row in load_rows(oxi_path):
        t_ref = _parse_time(row["time"], log_date)
        i = int(np.argmin(np.abs(t_app - t_ref)))
        if abs(t_app[i] - t_ref) <= tolerance:
            out.append((float(row["bpm"]), bpm_app[i], bool(reliable[i])))
    return out


def report(pairs) -> None:
    ref = np.array([p[0] for p in pairs])
    est = np.array([p[1] for p in pairs])
    rel = np.array([p[2] for p in pairs])
    has_est = ~np.isnan(est)

    print(f"{'ref':>5} {'app':>6} {'err':>6}  gate")
    for r, e, ok in pairs:
        e_txt = f"{e:6.1f} {e - r:+6.1f}" if not np.isnan(e) else "     -      -"
        print(f"{r:5.0f} {e_txt}  {'pass' if ok else '-'}")
    print()

    def line(name, mask):
        n = int(mask.sum())
        if n == 0:
            print(f"{name}: no samples")
            return
        err = est[mask] - ref[mask]
        txt = (f"{name}: n={n:3d}  MAE={np.abs(err).mean():5.2f}  "
               f"RMSE={np.sqrt((err ** 2).mean()):5.2f}  bias={err.mean():+5.2f} BPM  "
               f"within 5 BPM: {(np.abs(err) <= 5).mean() * 100:3.0f}%")
        if n >= 3 and np.std(ref[mask]) > 0 and np.std(est[mask]) > 0:
            txt += f"  r={np.corrcoef(est[mask], ref[mask])[0, 1]:.2f}"
        print(txt)

    line("all estimates    ", has_est)
    line("passed the gate  ", has_est & rel)
    print(f"coverage: {rel.mean() * 100:.0f}% of {len(pairs)} readings had an estimate that passed the gate")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("app_log", type=Path)
    ap.add_argument("oximeter_csv", type=Path, nargs="?",
                    help="optional; omit to use readings typed into the app")
    ap.add_argument("--tolerance", type=float, default=2.0, help="max time gap to match, s")
    args = ap.parse_args()

    rows = load_rows(args.app_log)
    if args.oximeter_csv:
        pairs = pairs_from_separate_csv(rows, args.oximeter_csv, args.tolerance)
    else:
        pairs = pairs_from_log(rows)
    if not pairs:
        raise SystemExit("No oximeter readings found. Type them into the app while logging "
                         "(digits + Enter), or pass a separate oximeter CSV.")
    report(pairs)


if __name__ == "__main__":
    main()
