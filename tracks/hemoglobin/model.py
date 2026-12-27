"""Anemia risk from inner-eyelid colour: a small logistic regression.

Features:
  base (7, chosen before any results): red-to-green ratio, CIELAB a* (redness) and
      b* (yellow-blue) of the inner-eyelid pixels. A paler eyelid = more likely anemic.
  top5 (2, added 2026-12-13): colour of the reddest 5% of eyelid pixels.
  sclera (4, added 2026-12-13): eyelid colour compared with the eye white in the same
      photo, so the lighting partly cancels out. Missing if no eye white is found; then
      the training median is used.
Chosen by eval/anemia_experiments.py (best cross-validated AUC; results/anemia_experiments.md).

The model is saved as plain JSON (no pickle) in models/anemia_model.json,
which is gitignored like every model file. Train it with:
    python -m eval.anemia_india

Two routes to an answer (added 2026-12-27, results/eyelid_light.md):
  direct     the photo's light is like the study photos': the 13-feature model, on the photo as it is.
  corrected  it is not (daylight is bluer than the study's lamp, so ordinary daylight photos land here):
             the photo is first scaled so that its eye white matches the study's, then a second model,
             trained on photos corrected in the same way, judges the 7 base features.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import (conjunctiva_features, correct_light, eye_white_colour, eye_white_light, feature_names,
                       find_sclera, red_maxed_out, sclera_relative_features, sclera_relative_names,
                       top_red_features, top_red_names)

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "anemia_model.json"
BASE_FEATURES = ["RG_mean", "RG_median", "a_mean", "a_median", "a_p10", "a_p90", "b_mean"]
FEATURES = BASE_FEATURES + top_red_names() + sclera_relative_names()
RANGE_MARGIN = 0.25              # allowed overshoot beyond the training range, as a share of that range
WHITE_MARGIN = 0.10              # same for the eye white, except towards yellow (RANGE_MARGIN): re-tinting the
                                 # dataset photos, slight yellow rarely changed the answer, slight green or blue often did
MAX_RED_MAXED = 0.05             # share of the eyelid with red at maximum; training photos: 0.012 at most
MAX_TINT = 3.0                   # light correction: largest allowed ratio between the channels' scale factors,
MAX_EXPOSURE = 3.0               # and largest overall brightening or darkening; beyond that, colours are lost
_IDX = [feature_names().index(f) for f in BASE_FEATURES]


def base_features(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """The 7 eyelid-only colour features (works on a cut-out with no eye white)."""
    f = conjunctiva_features(img_bgr, mask)
    return None if f is None else f[_IDX]


def features(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """All FEATURES for a photo at eyelid.WORK_WIDTH and its inner-eyelid mask. The sclera
    part is NaN if no eye white is found (the model then uses the training median)."""
    f = base_features(img_bgr, mask)
    if f is None:
        return None
    scl = find_sclera(img_bgr, mask)
    return np.concatenate([f, top_red_features(img_bgr, mask), sclera_relative_features(img_bgr, mask, scl)])


def _widen(lo, hi, margin=RANGE_MARGIN):
    m = margin * (hi - lo)
    return lo - m, hi + m


@dataclass
class CorrectedModel:
    """Logistic regression on the 7 base features of light-corrected photos."""
    reference: np.ndarray         # the study photos' median eye white (B, G, R amounts of light)
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float
    info: dict

    def features(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        white = eye_white_light(img_bgr, mask)
        return None if white is None else base_features(correct_light(img_bgr, white, self.reference), mask)

    def problem(self, img_bgr: np.ndarray, mask: np.ndarray) -> str:
        """Why the light can't be corrected, or ""."""
        white = eye_white_light(img_bgr, mask)
        if white is None:
            return "eye white not visible"
        gain = self.reference / np.maximum(white, 1e-3)
        if gain.max() / gain.min() > MAX_TINT:
            return "light too coloured"
        if gain.mean() > MAX_EXPOSURE:
            return "too dark"
        return "too bright" if gain.mean() < 1 / MAX_EXPOSURE else ""

    def probability(self, x: np.ndarray) -> float:
        return float(1.0 / (1.0 + np.exp(-(((np.asarray(x, float) - self.mean) / self.scale) @ self.coef + self.intercept))))


@dataclass
class Judgement:
    route: str                    # "direct" | "corrected" | "" (no answer)
    problem: str                  # what is unlike the study photos ("" on the direct route)
    probability: float | None = None
    threshold: float | None = None

    @property
    def flagged(self) -> bool | None:
        return None if self.probability is None else self.probability >= self.threshold


@dataclass
class AnemiaModel:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float              # probability at or above which we say "may be anemic"
    info: dict
    fill: np.ndarray | None = None  # training medians, used for missing (NaN) features
    lo: np.ndarray | None = None    # lowest / highest value of each feature in the training photos
    hi: np.ndarray | None = None
    white: np.ndarray | None = None  # eye-white colour in the training photos: [[a* min, max], [b* min, max]]
    corrected: CorrectedModel | None = None

    def judge(self, img_bgr: np.ndarray, mask: np.ndarray) -> Judgement | None:
        """The app's answer for one photo (eyelid.analyse's image and mask). None = no usable eyelid pixels."""
        x = features(img_bgr, mask)
        if x is None:
            return None
        problem = self.colour_problem(x, img_bgr, mask)
        if not problem:
            return Judgement("direct", "", self.probability(x), self.threshold)
        if "too bright" in problem or self.corrected is None:        # maxed-out red can't be recovered
            return Judgement("", problem)
        blocked = self.corrected.problem(img_bgr, mask)
        if blocked:
            return Judgement("", blocked)
        x = self.corrected.features(img_bgr, mask)
        return Judgement("corrected", problem, self.corrected.probability(x), self.corrected.threshold)

    def colour_problem(self, x: np.ndarray, img_bgr: np.ndarray, mask: np.ndarray) -> str:
        """"" if the photo's light and colours are like the training photos', else what is wrong.

        Outside them the score is a wild guess: yellow light alone can push it to "healthy" and
        a greenish eye white to "anemic", so the app shows no score. Checks, with limits taken
        from the training photos: red not maxed out, eye white near neutral, every feature in range."""
        if self.lo is None:
            return ""
        bright = "too bright" if red_maxed_out(img_bgr, mask) > MAX_RED_MAXED else ""
        tint = self._tint_problem(np.asarray(x, float), eye_white_colour(img_bgr, mask))
        return " + ".join(p for p in (bright, tint) if p)

    def _tint_problem(self, x: np.ndarray, white) -> str:
        if white is None:
            return "eye white not visible"
        (a_lo, a_hi), (b_lo, _) = (_widen(lo, hi, WHITE_MARGIN) for lo, hi in self.white)
        b_hi = _widen(*self.white[1])[1]
        lo, hi = _widen(self.lo, self.hi)                               # missing (NaN) features pass
        if white[1] > b_hi or x[FEATURES.index("b_mean")] > hi[FEATURES.index("b_mean")]:
            return "light too yellow"
        if white[0] < a_lo:                                             # after yellow, which also lowers a*
            return "light too green"
        if white[0] > a_hi or white[1] < b_lo or ((x > hi) | (x < lo)).any():
            return "unusual light"
        return ""

    def probability(self, x: np.ndarray) -> float:
        x = np.asarray(x, float)
        x = np.where(np.isnan(x), self.mean if self.fill is None else self.fill, x)
        z = (x - self.mean) / self.scale
        return float(1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept))))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(features=FEATURES, mean=self.mean.tolist(), scale=self.scale.tolist(),
                                        coef=self.coef.tolist(), intercept=self.intercept,
                                        fill=None if self.fill is None else self.fill.tolist(),
                                        lo=None if self.lo is None else self.lo.tolist(),
                                        hi=None if self.hi is None else self.hi.tolist(),
                                        white=None if self.white is None else self.white.tolist(),
                                        threshold=self.threshold, info=self.info,
                                        corrected=None if self.corrected is None else {
                                            k: v.tolist() if isinstance(v, np.ndarray) else v
                                            for k, v in vars(self.corrected).items()}), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "AnemiaModel":
        if not path.exists():
            raise FileNotFoundError(f"No anemia model at {path}. Train it first: python -m eval.anemia_india")
        d = json.loads(path.read_text())
        if d["features"] != FEATURES:
            raise ValueError("model was trained on different features; retrain: python -m eval.anemia_india")
        fill, lo, hi = (None if d.get(k) is None else np.array(d[k]) for k in ("fill", "lo", "hi"))
        if lo is None or d.get("white") is None:
            raise ValueError("the saved model has no colour ranges; retrain: python -m eval.anemia_india")
        return cls(np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), float(d["intercept"]),
                   float(d["threshold"]), d.get("info", {}), fill, lo, hi, np.array(d["white"]),
                   None if d.get("corrected") is None else CorrectedModel(
                       **{k: np.array(v) if isinstance(v, list) else v for k, v in d["corrected"].items()}))

    @classmethod
    def from_sklearn(cls, pipe, threshold: float, info: dict, X=None, whites=None) -> "AnemiaModel":
        """pipe = make_pipeline([SimpleImputer(median),] StandardScaler(), LogisticRegression())."""
        imp = pipe[0] if len(pipe) == 3 else None
        sc, lr = pipe[-2], pipe[-1]
        return cls(sc.mean_.copy(), sc.scale_.copy(), lr.coef_[0].copy(), float(lr.intercept_[0]), threshold, info,
                   None if imp is None else imp.statistics_.copy(),
                   None if X is None else np.nanmin(X, axis=0), None if X is None else np.nanmax(X, axis=0),
                   None if whites is None else np.array([np.min(whites, axis=0), np.max(whites, axis=0)]).T)


def unstable_exposure(model: AnemiaModel, image: np.ndarray, mask: np.ndarray, decision: bool) -> bool:
    """Probe brightness on the same region. This measures fragility, not confidence."""
    for gain in (0.85, 1.15):
        variant = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        x = features(variant, mask)
        if x is None or not np.isfinite(x).all() or (model.probability(x) >= model.threshold) != decision:
            return True
    return False
