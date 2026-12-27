"""Report frozen 30 s screener performance. Optional local CSV has patient_id,skin_tone."""
import csv
from collections import defaultdict

from eval.replay import apply_policy, measurements, region_results, score
from eval.tune_hr import ROOT, CHOICE, load_choice, recordings


SHOW_CONFIDENCE = ("high", "medium")     # the app's old rule; the current one is eval/accumulate_hr.py


def main():
    labels = {}
    path = ROOT / 'data/mcd_rppg/skin_tone.csv'
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                patient = row["patient_id"].strip()
                if patient in labels:
                    raise ValueError("Duplicate patient in skin-tone file")
                labels[patient] = row["skin_tone"].strip() or "Unlabelled"
    _, core, policy = load_choice(CHOICE)
    groups = defaultdict(list)
    for dataset, rec in recordings('test'):
        if dataset != 'mcd_rppg':
            continue
        rr = region_results(dataset, rec, core)
        bpm, ok = apply_policy(rr, policy)
        row = (rr, bpm, ok, measurements(rr, bpm, ok, core.window))
        groups["All"].append(row)
        groups["Skin tone / " + labels.get(rec.split('_')[0], 'Unlabelled')].append(row)
    if not groups:
        raise SystemExit("Missing MCD test data. See README.md.")
    print("# MCD held-out recordings with the screening confidence rule\n")
    print("Only medium and high confidence readings are displayed. The rule was evaluated on previously "
          "examined test data. Attempts with missing reference HR are excluded. No skin tone is inferred. "
          "An unlabelled row cannot establish performance across skin tones.\n")
    print("| Group | Recordings | Attempts | Shown | Within 5 BPM when shown | Within 5 BPM overall | MAE when shown |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for group, rows in groups.items():
        s = score(rows, SHOW_CONFIDENCE)
        within = f"{s['w5_shown']:.1f}%" if s['shown_pct'] else "n/a"
        print(f"| {group} | {len(rows)} | {s['n_meas']} | {s['shown_pct']:.1f}% | "
              f"{within} | {s['useful_pct']:.1f}% | {s['meas_mae']:.1f} BPM |")


if __name__ == "__main__":
    main()
