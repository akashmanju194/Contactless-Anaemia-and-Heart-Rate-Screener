"""MCD-rPPG loader (Hugging Face kyegorov/mcd_rppg, CC BY 4.0).

Egorov et al., "Gaze into the Heart: A Multi-View Video Dataset for rPPG and
Health Biomarkers Estimation", ACM Multimedia 2025. doi:10.1145/3746027.3758255

Layout used here (frontal webcam only, see scripts/download_mcd.py):
    video/<id>_FullHDwebcam_<step>.avi    MPEG-4 Part 2, 640x480, ~30 fps, 3 min
    meta/<id>_FullHDwebcam_<step>.txt     "<frame no>  <wall-clock time>" per recorded frame
    ppg_sync/<id>_FullHDwebcam_<step>.txt PPG resampled to the video: one row per
                                          *decoded* frame ("<value> <offset>")
    db.csv                                one row per recording: age, sex, pulse, Hb, ...
<step> is "before" (resting) or "after" (post-exercise, 15 squats).

There is no per-frame HR, so the reference HR is computed from the synced PPG
(see ppg_hr.py). Decoded frames can be fewer than meta rows (e.g. 5383 vs 5399);
the authors' ppg_sync matches the decoded count, so we use it with the first
N meta timestamps.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from .base import Dataset, Recording
from .ppg_hr import hr_series

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "mcd_rppg"
CAMERA = "FullHDwebcam"


class MCD(Dataset):
    """Each "subject" ID here is one recording: '<patient>_<step>', e.g. '1020_before'."""

    name = "mcd_rppg"

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        super().__init__(root)
        self._db: dict[tuple[str, str], dict] = {}
        db = self.root / "db.csv"
        if db.exists():
            with db.open() as f:
                for r in csv.DictReader(f):
                    if r["camera"] == CAMERA:
                        self._db[(r["patient_id"], r["step"])] = r

    def subject_ids(self) -> list[str]:
        ids = []
        for v in sorted((self.root / "video").glob(f"*_{CAMERA}_*.avi")):
            pid, _, step = v.stem.split("_")
            if (self.root / "ppg_sync" / f"{v.stem}.txt").exists() and (self.root / "meta" / f"{v.stem}.txt").exists():
                ids.append(f"{pid}_{step}")
        return ids

    def info(self, rec_id: str) -> dict:
        pid, step = rec_id.split("_")
        return self._db.get((pid, step), {})

    def load(self, rec_id: str) -> Recording:
        pid, step = rec_id.split("_")
        stem = f"{pid}_{CAMERA}_{step}"
        stamps = []
        for line in (self.root / "meta" / f"{stem}.txt").read_text().splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                stamps.append(datetime.fromisoformat(parts[1].strip()).timestamp())
        ppg = np.array([float(l.split()[0]) for l in
                        (self.root / "ppg_sync" / f"{stem}.txt").read_text().splitlines() if l.strip()])
        n = min(len(ppg), len(stamps))
        t = np.array(stamps[:n]) - stamps[0]
        ppg = ppg[:n]
        # gt_hr: HR over the 10 s ending at each second (for plots/summaries).
        # reference_hr() for an estimate uses the beats inside its exact window.
        times, hr, peaks = hr_series(t, ppg, window=10.0, step=1.0)
        meta = self.info(rec_id)
        return Recording(dataset=self.name, subject_id=rec_id, video_path=self.root / "video" / f"{stem}.avi",
                         gt_time=times, gt_hr=hr, frame_times=t, skin_tone=None, peak_times=peaks,
                         extra=dict(step=step, db_pulse=_f(meta.get("pulse")), sex=meta.get("sex"),
                                    age=_f(meta.get("age")), n_meta_frames=len(stamps), n_ppg=len(ppg)))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")
