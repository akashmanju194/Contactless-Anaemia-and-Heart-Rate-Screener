"""Common interface for rPPG benchmark datasets.

Every loader returns `Recording` objects, so evaluation code never needs to
know which dataset it is looking at.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Recording:
    dataset: str
    subject_id: str
    video_path: Path
    gt_time: np.ndarray            # seconds, one entry per ground-truth sample
    gt_hr: np.ndarray              # BPM from the reference device, same length as gt_time
    frame_times: np.ndarray | None = None  # seconds per video frame, if the dataset gives them
    skin_tone: str | None = None   # Fitzpatrick type ("I".."VI") or group label, if known

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time in seconds, BGR frame) for every frame of the video."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open {self.video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if self.frame_times is not None and i < len(self.frame_times):
                    t = float(self.frame_times[i])
                else:
                    t = i / fps
                yield t, frame
                i += 1
        finally:
            cap.release()

    def reference_hr(self, t_start: float, t_end: float) -> float:
        """Mean reference HR over [t_start, t_end]: what an estimate over that window should match."""
        m = (self.gt_time >= t_start) & (self.gt_time <= t_end) & np.isfinite(self.gt_hr)
        return float(np.mean(self.gt_hr[m])) if m.any() else float("nan")


class Dataset(ABC):
    name: str

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @abstractmethod
    def subject_ids(self) -> list[str]: ...

    @abstractmethod
    def load(self, subject_id: str) -> Recording: ...

    def __iter__(self) -> Iterator[Recording]:
        for s in self.subject_ids():
            yield self.load(s)
