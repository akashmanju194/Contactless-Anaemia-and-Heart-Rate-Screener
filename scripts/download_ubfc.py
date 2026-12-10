"""Download UBFC-rPPG DATASET_2 subjects from the public Google Drive folder.

    python scripts/download_ubfc.py --list              # list subjects, no download
    python scripts/download_ubfc.py subject1 subject3   # download these
    python scripts/download_ubfc.py --first 5           # the 5 lowest-numbered subjects

Files go to data/ubfc/<subject>/{vid.avi, ground_truth.txt}. data/ is gitignored:
the dataset's licence does not allow redistribution.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import gdown

FOLDER_URL = "https://drive.google.com/drive/folders/1o0XU4gTIo46YfwaWjIgbtCncc-oF44Xk"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "ubfc"


def list_dataset2() -> dict[str, dict[str, str]]:
    """{subject: {filename: drive_id}} for DATASET_2 only."""
    files = gdown.download_folder(url=FOLDER_URL, skip_download=True, quiet=True,
                                  output=str(OUT_DIR / ".listing"))
    subjects: dict[str, dict[str, str]] = {}
    for f in files:
        parts = Path(f.path).parts
        if len(parts) == 3 and parts[0] == "DATASET_2":
            subjects.setdefault(parts[1], {})[parts[2]] = f.id
    return dict(sorted(subjects.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subjects", nargs="*")
    ap.add_argument("--first", type=int)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    subjects = list_dataset2()
    if args.list:
        print(f"{len(subjects)} subjects: {' '.join(subjects)}")
        return
    wanted = list(subjects)[: args.first] if args.first else args.subjects
    failed = []
    for s in wanted:
        for name in ("ground_truth.txt", "vid.avi"):
            dest = OUT_DIR / s / name
            if dest.exists() and dest.stat().st_size > 0:
                print(f"skip {s}/{name} (exists)")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"download {s}/{name}", flush=True)
            try:
                gdown.download(id=subjects[s][name], output=str(dest), quiet=True, resume=True)
            except Exception as e:  # Drive's per-file quota ("too many users") is common
                print(f"  FAILED {s}/{name}: {type(e).__name__}: {str(e).strip().splitlines()[0]}")
                print(f"  browser link: https://drive.google.com/uc?id={subjects[s][name]}")
                failed.append(f"{s}/{name}")
    if failed:
        print(f"\n{len(failed)} file(s) failed (re-run later; finished files are skipped): {' '.join(failed)}")


if __name__ == "__main__":
    main()
