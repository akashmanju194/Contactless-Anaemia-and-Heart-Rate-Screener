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
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import (conjunctiva_features, feature_names, find_sclera, sclera_relative_features,
                       sclera_relative_names, top_red_features, top_red_names)

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "anemia_model.json"
BASE_FEATURES = ["RG_mean", "RG_median", "a_mean", "a_median", "a_p10", "a_p90", "b_mean"]
FEATURES = BASE_FEATURES + top_red_names() + sclera_relative_names()
RANGE_MARGIN = 0.25              # allowed overshoot beyond the training range, as a share of that range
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

    def colour_problem(self, x: np.ndarray) -> str:
        """"" if the photo's eyelid colours are like the training photos', else what is wrong. Far outside
        them the score is a wild guess (warm light alone can push it to 0 = "healthy"), so show none."""
        if self.lo is None:
            return ""
        x, margin = np.asarray(x, float), RANGE_MARGIN * (self.hi - self.lo)
        over, under = x > self.hi + margin, x < self.lo - margin        # missing (NaN) counts as neither
        if over[FEATURES.index("b_mean")]:
            return "light too yellow"
        return "unusual light or colours" if (over | under).any() else ""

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
                                        threshold=self.threshold, info=self.info), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "AnemiaModel":
        if not path.exists():
            raise FileNotFoundError(f"No anemia model at {path}. Train it first: python -m eval.anemia_india")
        d = json.loads(path.read_text())
        if d["features"] != FEATURES:
            raise ValueError("model was trained on different features; retrain: python -m eval.anemia_india")
        fill, lo, hi = (None if d.get(k) is None else np.array(d[k]) for k in ("fill", "lo", "hi"))
        if lo is None:
            raise ValueError("the saved model has no colour ranges; retrain: python -m eval.anemia_india")
        return cls(np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), float(d["intercept"]),
                   float(d["threshold"]), d.get("info", {}), fill, lo, hi)

    @classmethod
    def from_sklearn(cls, pipe, threshold: float, info: dict, X=None) -> "AnemiaModel":
        """pipe = make_pipeline([SimpleImputer(median),] StandardScaler(), LogisticRegression())."""
        imp = pipe[0] if len(pipe) == 3 else None
        sc, lr = pipe[-2], pipe[-1]
        return cls(sc.mean_.copy(), sc.scale_.copy(), lr.coef_[0].copy(), float(lr.intercept_[0]), threshold, info,
                   None if imp is None else imp.statistics_.copy(),
                   None if X is None else np.nanmin(X, axis=0), None if X is None else np.nanmax(X, axis=0))
