"""Download part of MCD-rPPG (Hugging Face: kyegorov/mcd_rppg, CC BY 4.0).

The full dataset is ~135 GB (600 subjects x 2 states x 3 cameras). This fetches
only the frontal webcam ("FullHDwebcam", view=front) for N subjects, both
resting ("before") and post-exercise ("after"), plus their ground truth:

    video/<id>_FullHDwebcam_<step>.avi        3-min facial video
    ppg_sync/<id>_FullHDwebcam_<step>.txt      PPG synchronised to that video
    ppg_sync_npy/mcd__<id>__<step>_front.npy   same, as NumPy
    meta/<id>_FullHDwebcam_<step>.txt          per-recording metadata
    ppg/<id>_<step>.PW, ecg/<id>_<step>.json   raw 100 Hz PPG / ECG
    db.csv, README.md, readme.txt              subject table and dataset card

    python scripts/download_mcd.py --subjects 30 --dry-run
    python scripts/download_mcd.py --subjects 30

Re-running resumes: finished files are skipped, partial files continue.
Files go to data/mcd_rppg/ (gitignored).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "kyegorov/mcd_rppg"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "mcd_rppg"


def subject_ids(n: int) -> list[str]:
    """First n subject IDs in db.csv order (downloads db.csv first)."""
    db = hf_hub_download(REPO, "db.csv", repo_type="dataset", local_dir=OUT_DIR, token=False)
    ids: list[str] = []
    with open(db) as f:
        for row in csv.DictReader(f):
            if row["patient_id"] not in ids:
                ids.append(row["patient_id"])
    return ids[:n]


def patterns(ids: list[str]) -> list[str]:
    pats = ["db.csv", "README.md", "readme.txt"]
    for i in ids:
        for step in ("before", "after"):
            pats += [f"video/{i}_FullHDwebcam_{step}.avi",
                     f"ppg_sync/{i}_FullHDwebcam_{step}.txt",
                     f"ppg_sync_npy/mcd__{i}__{step}_front.npy",
                     f"meta/{i}_FullHDwebcam_{step}.txt",
                     f"ppg/{i}_{step}.PW",
                     f"ecg/{i}_{step}.json"]
    return pats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true", help="list files and sizes, download nothing")
    args = ap.parse_args()

    ids = subject_ids(args.subjects)
    print(f"{len(ids)} subjects: {' '.join(ids)}")
    res = snapshot_download(REPO, repo_type="dataset", local_dir=OUT_DIR, allow_patterns=patterns(ids),
                            token=False, max_workers=4, dry_run=args.dry_run)
    if args.dry_run:
        todo = [f for f in res if getattr(f, "will_download", True)]
        size = sum(getattr(f, "file_size", 0) for f in res)
        print(f"{len(res)} files, {size / 1e9:.2f} GB total, {len(todo)} still to download")
    else:
        print(f"done -> {res}")


if __name__ == "__main__":
    main()
