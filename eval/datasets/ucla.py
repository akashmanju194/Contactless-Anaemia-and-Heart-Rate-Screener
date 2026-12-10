"""UCLA-rPPG loader.

Wang et al., "Synthetic Generation of Face Videos with Plethysmograph
Physiology", CVPR 2022 (UCLA-rPPG dataset).

Layout (one folder per subject_session, e.g. data/ucla_samples/1_1/):
    vid.avi      face video (MISSING in the current sample download)
    vid_ts.txt   one timestamp per video frame, "YYYYMMDDhhmmss" + microseconds
    hr.csv       one HR value per frame from the finger oximeter
    ppg.csv      one PPG value per frame
    decoded.txt  raw oximeter stream (first line: Unix time; then "ppg-spo2-hr")
subject_ids() lists only folders that have a video, so the evaluation
skips ground-truth-only folders; ground_truth_only() reports those.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from .base import Dataset, Recording

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "ucla_samples"
VIDEO_NAMES = ("vid.avi", "vid.mp4", "video.avi")


def _ts(s: str) -> float:
    s = s.strip()
    return datetime.strptime(s[:14], "%Y%m%d%H%M%S").timestamp() + int(s[14:] or 0) / 10 ** len(s[14:])


class UCLA(Dataset):
    name = "ucla"

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        super().__init__(root)

    def _folders(self) -> list[Path]:
        return sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "hr.csv").exists()) \
            if self.root.exists() else []

    def _video(self, folder: Path) -> Path | None:
        return next((folder / n for n in VIDEO_NAMES if (folder / n).exists()), None)

    def subject_ids(self) -> list[str]:
        return [p.name for p in self._folders() if self._video(p)]

    def ground_truth_only(self) -> list[str]:
        return [p.name for p in self._folders() if not self._video(p)]

    def ground_truth(self, sid: str) -> tuple[np.ndarray, np.ndarray]:
        folder = self.root / sid
        t = np.array([_ts(l) for l in (folder / "vid_ts.txt").read_text().split() if l.strip()])
        hr = np.loadtxt(folder / "hr.csv", ndmin=1)
        n = min(len(t), len(hr))
        t, hr = t[:n] - t[0], hr[:n]
        return t, np.where((hr >= 30) & (hr <= 220), hr, np.nan)

    def load(self, sid: str) -> Recording:
        t, hr = self.ground_truth(sid)
        video = self._video(self.root / sid)
        if video is None:
            raise FileNotFoundError(f"{self.root / sid}: no video file")
        return Recording(dataset=self.name, subject_id=sid, video_path=video, gt_time=t, gt_hr=hr,
                         frame_times=t, skin_tone=None)
