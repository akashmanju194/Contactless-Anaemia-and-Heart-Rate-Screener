"""One eyelid picture in, one number out. No camera, no interface."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from tracks.hemoglobin import eyelid
from tracks.hemoglobin.pallor import PallorModel


@dataclass
class Look:
    """One picture of an eyelid."""
    ok: bool
    reason: str = ""                     # why it can't be used (eyelid.py's words)
    redness: float | None = None
    result: eyelid.EyelidResult | None = field(default=None, repr=False)

    def outline(self) -> np.ndarray:
        """The picture with the measured area drawn on it (memory only)."""
        img = cv2.resize(self.result.image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        soft = cv2.resize(self.result.mask.astype(np.float32), None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
        mask = (cv2.GaussianBlur(soft, (0, 0), 5) > 0.5).astype(np.uint8)        # smooth line, same area
        lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, lines, -1, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.drawContours(img, lines, -1, (69, 90, 14), 2, cv2.LINE_AA)
        return img


def check_picture(img: np.ndarray | None, model: PallorModel, box=None) -> Look:
    """One still picture; `box` (x, y, w, h in its pixels) if the person marked the eyelid."""
    if img is None:
        return Look(False, "unreadable")
    if min(img.shape[:2]) < 64 or max(img.shape[:2]) > 8 * min(img.shape[:2]):
        return Look(False, "too small")
    return measure(eyelid.analyse(img, box=box), model)


def measure(r: eyelid.EyelidResult, model: PallorModel) -> Look:
    return Look(True, "", model.redness(r.image, r.mask), r) if r.ok else Look(False, r.reason)


def measure_frames(results: list[eyelid.EyelidResult], model: PallorModel) -> Look:
    """Several camera frames of one eyelid taken within a second or two count as one picture: the middle one."""
    looks = sorted((measure(r, model) for r in results if r.ok), key=lambda v: v.redness)
    return looks[len(looks) // 2] if looks else Look(False, eyelid.NOT_FOUND)
