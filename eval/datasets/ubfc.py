"""UBFC-rPPG DATASET_2 loader.

Layout: data/ubfc/subjectN/{vid.avi, ground_truth.txt}
ground_truth.txt has three whitespace-separated lines, one value per video frame:
    line 1: PPG waveform from a CMS50E finger pulse oximeter
    line 2: heart rate (BPM) reported by the oximeter
    line 3: time stamp of each frame, seconds
Subjects sit ~1 m from a webcam (640x480, ~30 fps, uncompressed) under
mixed indoor light. Skin tones are mostly Fitzpatrick II-III; the dataset
gives no per-subject label, so skin_tone is None.

Reference: Bobbia et al., "Unsupervised skin tissue segmentation for remote
photoplethysmography", Pattern Recognition Letters, 2019.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .base import Dataset, Recording

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "ubfc"


class UBFC(Dataset):
    name = "ubfc"

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        super().__init__(root)

    def subject_ids(self) -> list[str]:
        ids = [p.name for p in self.root.glob("subject*")
               if (p / "vid.avi").is_file() and (p / "ground_truth.txt").is_file()]
        return sorted(ids, key=lambda s: int(re.sub(r"\D", "", s)))

    def load(self, subject_id: str) -> Recording:
        folder = self.root / subject_id
        lines = (folder / "ground_truth.txt").read_text().strip().splitlines()
        if len(lines) < 3:
            raise ValueError(f"{folder}/ground_truth.txt: expected 3 lines, got {len(lines)}")
        ppg, hr, t = (np.array(line.split(), dtype=np.float64) for line in lines[:3])
        if not (len(ppg) == len(hr) == len(t)):
            raise ValueError(f"{folder}/ground_truth.txt: line lengths differ")
        t = t - t[0]
        hr = np.where((hr >= 30) & (hr <= 220), hr, np.nan)  # oximeter dropouts read as 0
        return Recording(dataset=self.name, subject_id=subject_id, video_path=folder / "vid.avi",
                         gt_time=t, gt_hr=hr, frame_times=t, skin_tone=None)
