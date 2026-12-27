"""Where frames come from: a webcam, or a recorded study video played at its real speed.

macOS only lets the main thread ask for camera permission, so CameraLoop.run() is meant to be the
main thread's job; everything else asks it for things through want().
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class Want:
    kind: str = "off"                    # "off" | "camera" | "recording"
    index: int = 0
    size: tuple[int, int] = (640, 480)


class CameraLoop:
    def __init__(self, recording: Callable[[], object] | None = None):
        self._recording = recording      # returns an eval.datasets Recording
        self._want = Want()
        self._cond = threading.Condition()
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._queue: deque[tuple[float, np.ndarray]] = deque(maxlen=150)      # 5 s for the heart-rate worker
        self._times: deque[float] = deque(maxlen=60)
        self._stop = False
        self.status = "off"              # "off" | "opening" | "on" | "unavailable" | "ended"
        self.keep_queue = False

    # ---- used by the other threads
    def want(self, want: Want) -> None:
        with self._cond:
            if want != self._want or self.status in ("unavailable", "ended"):
                self._want, self._latest = want, None
                self.status = "off" if want.kind == "off" else "opening"
                self._queue.clear()
                self._times.clear()
                self._cond.notify_all()

    @property
    def wanted(self) -> Want:
        return self._want

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    @property
    def fps(self) -> float:
        t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 5 and t[-1] > t[0] else 0.0

    def latest(self, after: int = -1, timeout: float = 1.0) -> tuple[int, float, np.ndarray] | None:
        with self._cond:
            self._cond.wait_for(lambda: self._stop or (self._latest is not None and self._latest[0] > after), timeout)
            return self._latest if self._latest is not None and self._latest[0] > after else None

    def next_frame(self, timeout: float = 0.5) -> tuple[float, np.ndarray] | None:
        """Every frame, in order (for the pulse signal, where a dropped frame is lost evidence)."""
        with self._cond:
            self._cond.wait_for(lambda: self._stop or self._queue, timeout)
            return self._queue.popleft() if self._queue else None

    def clear_queue(self) -> None:
        with self._cond:
            self._queue.clear()

    # ---- main thread
    def _publish(self, want: Want, n: int, t: float, frame: np.ndarray) -> None:
        with self._cond:
            if self._want != want:           # asked for something else while this frame was being read
                return
            self.status = "on"
            self._latest = (n, t, frame)
            self._times.append(t)
            if self.keep_queue:
                self._queue.append((t, frame))
            self._cond.notify_all()

    def run(self) -> None:
        n = 0
        while not self._stop:
            with self._cond:
                self._cond.wait_for(lambda: self._stop or (self._want.kind != "off" and self.status == "opening"), 0.5)
                want = self._want
                if self._stop or want.kind == "off" or self.status != "opening":
                    continue
            n = self._play(want, n) if want.kind == "recording" else self._film(want, n)

    def _changed(self, want: Want) -> bool:
        return self._stop or self._want != want

    def _finish(self, want: Want, status: str) -> None:
        with self._cond:
            if self._want == want:
                self.status, self._latest = status, None
                self._cond.notify_all()

    def _film(self, want: Want, n: int) -> int:
        cap = cv2.VideoCapture(want.index)
        try:
            if not cap.isOpened():
                self._finish(want, "unavailable")
                return n
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, want.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want.size[1])
            missed = 0
            while not self._changed(want):
                ok, frame = cap.read()
                t = time.monotonic()
                if not ok or frame is None:
                    missed += 1                              # a few empty reads are normal while it wakes up
                    if missed > 60:
                        self._finish(want, "unavailable")
                        break
                    time.sleep(0.05)
                    continue
                missed, n = 0, n + 1
                self._publish(want, n, t, frame)
        finally:
            cap.release()
        return n

    def _play(self, want: Want, n: int) -> int:
        try:
            frames = self._recording().frames()
            begin = None
            for t, frame in frames:
                if self._changed(want):
                    return n
                begin = time.monotonic() - t if begin is None else begin
                time.sleep(max(0.0, begin + t - time.monotonic()))
                n += 1
                self._publish(want, n, begin + t, frame)
            self._finish(want, "ended")
        except (OSError, StopIteration, FileNotFoundError, cv2.error):
            self._finish(want, "unavailable")
        return n
