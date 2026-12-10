"""Common interface for rPPG benchmark datasets.

Every loader returns `Recording` objects, so evaluation code never needs to
know which dataset it is looking at.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .ppg_hr import hr_in_window
from .raw_avi import is_uncompressed_avi, iter_frames


@dataclass
class Recording:
    dataset: str
    subject_id: str
    video_path: Path
    gt_time: np.ndarray            # seconds, one entry per ground-truth sample
    gt_hr: np.ndarray              # BPM from the reference device, same length as gt_time
    frame_times: np.ndarray | None = None  # seconds per video frame, if the dataset gives them
    skin_tone: str | None = None   # Fitzpatrick type ("I".."VI") or group label, if known
    peak_times: np.ndarray | None = None   # contact-PPG beat times, when HR is derived from PPG
    extra: dict = field(default_factory=dict)  # dataset-specific info (condition, age, ...)

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time in seconds, BGR frame) for every frame of the video.

        Uncompressed AVI (e.g. UBFC) is read with our own reader, because the
        FFmpeg inside opencv-python crashes on it; everything else uses OpenCV.
        """
        if is_uncompressed_avi(self.video_path):
            fps, source = 30.0, iter_frames(self.video_path)
        else:
            fps, source = self._opencv_frames()
        for i, frame in enumerate(source):
            if self.frame_times is not None and i < len(self.frame_times):
                t = float(self.frame_times[i])
            else:
                t = i / fps
            yield t, frame

    def _opencv_frames(self):
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open {self.video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        def gen():
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        return
                    yield frame
            finally:
                cap.release()
        return fps, gen()

    def reference_hr(self, t_start: float, t_end: float) -> float:
        """Reference HR over [t_start, t_end]: what an estimate over that window should match.

        From contact-PPG beats inside the window when available, otherwise the
        mean of the device's HR readings in the window.
        """
        if self.peak_times is not None:
            return hr_in_window(self.peak_times, t_start, t_end)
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
