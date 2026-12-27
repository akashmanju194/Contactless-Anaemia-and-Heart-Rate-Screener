"""How red is the inner eyelid? One number, and three possible answers.

Blood is red because hemoglobin swallows green light. Less hemoglobin, paler eyelid. The number is

    redness = log(red / green) of the eyelid  -  half of  log(red / green) of the eye white

in amounts of light, so a brighter or dimmer photo gives the same number. The eye white shows the colour
of the lamp. Subtracting all of it would be right if every eye white were the same white; they aren't
(many are a little yellow or brown, common in India), so half of it is the compromise that held up best
across the study photos and ordinary phone photos (results/anemia_india.md).

Two cut-offs give three answers: "pale", "unsure", "fine". Set by eval/anemia_india.py, stored in
models/anemia_model.json (gitignored).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .features import eye_white_light, to_linear

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "anemia_model.json"
SHARE = 0.5                              # how much of the eye white's tint is subtracted


def red_green(img_bgr: np.ndarray, mask: np.ndarray) -> tuple[float, float | None]:
    """log(red/green) of the eyelid, and of the eye white (None if no white is visible)."""
    px = img_bgr[mask]
    clear = (px.max(axis=1) < 250) | (px[:, 0] < 120)                 # leave out shiny wet spots
    light = np.maximum(to_linear(px[clear] if clear.sum() >= 50 else px), 1e-3)
    white = eye_white_light(img_bgr, mask)
    return (float(np.median(np.log(light[:, 2] / light[:, 1]))),
            None if white is None else float(np.log(max(white[2], 1e-3) / max(white[1], 1e-3))))


@dataclass
class PallorModel:
    pale: float                          # below this: "pale"
    fine: float                          # from this up: "fine"
    white: float                         # the study's usual eye white, used when none is visible
    info: dict = field(default_factory=dict)

    def redness(self, img_bgr: np.ndarray, mask: np.ndarray) -> float:
        lid, white = red_green(img_bgr, mask)
        return lid - SHARE * (self.white if white is None else white)

    def level(self, number: float) -> str:
        return "pale" if number < self.pale else "fine" if number >= self.fine else "unsure"

    def contradict(self, numbers: list[float]) -> bool:
        """Some pictures say pale and some say fine, and neither has three quarters of them."""
        kinds = [self.level(v) for v in numbers]
        return "pale" in kinds and "fine" in kinds and max(kinds.count("pale"), kinds.count("fine")) < 0.75 * len(kinds)

    def answer(self, numbers: list[float]) -> str:
        """One or more pictures of the same person: the middle number decides, unless they contradict each other."""
        return "unsure" if self.contradict(numbers) else self.level(float(np.median(numbers)))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "PallorModel":
        if not path.exists():
            raise FileNotFoundError(f"No eyelid model at {path}. Make it with: python -m eval.anemia_india")
        d = json.loads(path.read_text())
        if "pale" not in d:
            raise ValueError("the eyelid model is from an older version. Make it again: python -m eval.anemia_india")
        return cls(**d)
