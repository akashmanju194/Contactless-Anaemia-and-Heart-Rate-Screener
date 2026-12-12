"""Frame-by-frame heart-rate pipeline, shared by the live app and offline video runs.

Feed it (frame, timestamp) pairs from any source: webcam, video file or dataset.
It tracks the face, collects skin colour per region, and re-estimates heart
rate once every `update_every` seconds of *source* time (so a video processed
faster or slower than real time gives the same results).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .estimator import HeartRateEstimator, HREstimate
from .profiles import HRProfile, get_profile
from .roi import DEFAULT_MODEL_PATH, FaceROITracker, FrameROIs

FACE_LOST_RESET_SEC = 0.5  # a gap longer than this would corrupt the window, so start over


@dataclass
class FrameResult:
    rois: FrameROIs | None        # None = no face in this frame
    latest: HREstimate | None     # newest estimate (None until the window is full)
    updated: bool                 # True on the frame where a new estimate was made


class HeartRatePipeline:
    """`profile`: a name from profiles.PROFILES ("tuned" default, "legacy") or an HRProfile."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH,
                 profile: HRProfile | str | None = None, update_every: float = 1.0):
        self.profile = p = get_profile(profile)
        self.tracker = FaceROITracker(model_path, skin_filter=p.skin_filter, face_region=p.face_region)
        self.estimator = HeartRateEstimator(window_sec=p.window_sec, snr_threshold_db=p.snr_threshold_db,
                                            method=p.method, agreement_bpm=p.agreement_bpm)
        self.update_every = update_every
        self._last_update: float | None = None
        self._last_face_t: float | None = None
        self.latest: HREstimate | None = None

    def close(self) -> None:
        self.tracker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def reset(self) -> None:
        """Forget the buffered signal (e.g. after the camera adjusted itself)."""
        self.estimator.reset()
        self.latest = None

    def process(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        """`t` = frame time in seconds (any origin, must increase)."""
        rois = self.tracker.process(frame_bgr, int(t * 1000))
        if rois is None:
            if self._last_face_t is not None and t - self._last_face_t > FACE_LOST_RESET_SEC:
                self.reset()
                self._last_face_t = None
        else:
            self._last_face_t = t
            self.estimator.add_sample(t, {**rois.roi_rgb, "all": rois.mean_rgb})

        updated = False
        if self._last_update is None:
            self._last_update = t
        elif t - self._last_update >= self.update_every:
            self._last_update = t
            self.latest = self.estimator.estimate()
            updated = True
        return FrameResult(rois=rois, latest=self.latest, updated=updated)
