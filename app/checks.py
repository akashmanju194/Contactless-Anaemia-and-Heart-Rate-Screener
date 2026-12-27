"""One eyelid picture (or several webcam frames) in, one careful answer out. No camera, no interface."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel, Judgement

GOOD_FRAMES = 4                          # webcam: usable frames needed before taking the picture
AGREE = 0.75                             # share of those frames that must give the same answer


@dataclass
class EyeOutcome:
    ok: bool
    reason: str = ""                     # why there is no usable picture (eyelid.py's words)
    flagged: bool | None = None          # None = picture is fine, but no answer
    route: str = ""                      # "direct" | "corrected" | ""
    problem: str = ""                    # what is unusual about the light
    score: float | None = None           # log-odds above (+) or below (-) the cut-off
    frames: int = 1
    agreeing: int = 1
    result: eyelid.EyelidResult | None = field(default=None, repr=False)

    def outline(self) -> np.ndarray:
        """The picture with the measured area drawn on it (memory only)."""
        img = cv2.resize(self.result.image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        soft = cv2.resize(self.result.mask.astype(np.float32), None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
        mask = (cv2.GaussianBlur(soft, (0, 0), 5) > 0.5).astype(np.uint8)        # smooth line, same area
        lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, lines, -1, (236, 241, 238), 4, cv2.LINE_AA)
        cv2.drawContours(img, lines, -1, (43, 24, 163), 2, cv2.LINE_AA)
        return img


def _score(j: Judgement) -> float:
    logit = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))
    return logit(j.probability) - logit(j.threshold)


def judge_looks(looks: list[eyelid.EyelidResult], model: AnemiaModel) -> EyeOutcome:
    """Answer from one or more usable looks at the same eyelid: the middle score. If the frames
    disagree about the answer, say so instead of picking one."""
    judged = [(r, model.judge(r.image, r.mask)) for r in looks if r.ok]
    judged = [(r, j) for r, j in judged if j is not None]
    if not judged:
        return EyeOutcome(False, looks[0].reason if looks else eyelid.NOT_FOUND)
    answered = [(r, j, _score(j)) for r, j in judged if j.probability is not None]
    if len(answered) < max(1, len(judged) / 2):                       # mostly unusable light
        r, j = max(judged, key=lambda v: (v[1].probability is None, v[0].sharpness))
        return EyeOutcome(True, problem=j.problem, frames=len(judged), agreeing=0, result=r)
    middle = float(np.median([s for *_, s in answered]))
    same = [(r, j, s) for r, j, s in answered if (s >= 0) == (middle >= 0)]
    r, j, _ = max(same or answered, key=lambda v: v[0].sharpness)
    split = len(same) < AGREE * len(answered)
    return EyeOutcome(True, flagged=None if split else middle >= 0, route=j.route,
                      problem="frames disagree" if split else j.problem, score=middle,
                      frames=len(answered), agreeing=len(same), result=r)


def check_picture(img: np.ndarray | None, model: AnemiaModel, box=None) -> EyeOutcome:
    """One still picture (photo file, or a frame with a hand-drawn box in its pixels)."""
    if img is None:
        return EyeOutcome(False, "unreadable")
    if min(img.shape[:2]) < 64 or max(img.shape[:2]) > 8 * min(img.shape[:2]):
        return EyeOutcome(False, "too small")
    r = eyelid.analyse(img, box=box)
    return judge_looks([r], model) if r.ok else EyeOutcome(False, r.reason)


LAMPS = (("This light", (1, 1, 1)), ("Warm lamp", (.5, .95, 1.2)), ("Cool daylight", (1.3, 1, .82)), ("Half the light", (.5, .5, .5)))


def lamp_test(outcome: EyeOutcome, model: AnemiaModel) -> list[tuple[str, np.ndarray, EyeOutcome]]:
    """The same picture in imitated light, judged afresh. A demonstration; never used as the result."""
    from tracks.hemoglobin.features import from_linear, to_linear
    out = []
    for name, bgr in LAMPS:
        img = from_linear(to_linear(outcome.result.image) * np.array(bgr))
        out.append((name, img, check_picture(img, model)))
    return out
