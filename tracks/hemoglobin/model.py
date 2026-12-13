"""Anemia risk from inner-eyelid colour: a small logistic regression.

Features (chosen before any results, to be less sensitive to camera brightness
than raw R, G, B levels): the red-to-green ratio and CIELAB a* (redness) and
b* (yellow-blue) of the inner-eyelid pixels. A paler eyelid = less red = more
likely anemic.

The model is saved as plain JSON (no pickle) in models/anemia_model.json,
which is gitignored like every model file. Train it with:
    python -m eval.anemia_india
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import conjunctiva_features, feature_names

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "anemia_model.json"
FEATURES = ["RG_mean", "RG_median", "a_mean", "a_median", "a_p10", "a_p90", "b_mean"]
_IDX = [feature_names().index(f) for f in FEATURES]


def features(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    f = conjunctiva_features(img_bgr, mask)
    return None if f is None else f[_IDX]


@dataclass
class AnemiaModel:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float              # probability at or above which we say "may be anemic"
    info: dict

    def probability(self, x: np.ndarray) -> float:
        z = (np.asarray(x, float) - self.mean) / self.scale
        return float(1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept))))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(features=FEATURES, mean=self.mean.tolist(), scale=self.scale.tolist(),
                                        coef=self.coef.tolist(), intercept=self.intercept,
                                        threshold=self.threshold, info=self.info), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "AnemiaModel":
        if not path.exists():
            raise FileNotFoundError(f"No anemia model at {path}. Train it first: python -m eval.anemia_india")
        d = json.loads(path.read_text())
        if d["features"] != FEATURES:
            raise ValueError("model was trained on different features; retrain: python -m eval.anemia_india")
        return cls(np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), float(d["intercept"]),
                   float(d["threshold"]), d.get("info", {}))

    @classmethod
    def from_sklearn(cls, pipe, threshold: float, info: dict) -> "AnemiaModel":
        sc, lr = pipe[0], pipe[-1]
        return cls(sc.mean_.copy(), sc.scale_.copy(), lr.coef_[0].copy(), float(lr.intercept_[0]), threshold, info)
