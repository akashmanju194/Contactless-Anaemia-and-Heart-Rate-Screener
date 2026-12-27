"""Offline person-level checks for Hb prediction and sensitivity to simulated light."""
from math import ceil

import cv2
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from eval.anemia_india import fit, pick_threshold
from eval.datasets import eyes_defy
from eval.light_test import LIGHTS
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel, features, BASE_FEATURES


def interval_errors(X, y, folds, regressor):
    """Within each training fold reserve 20 people to calibrate a 90% prediction interval."""
    errors, radii = [], []
    for i, (train, test) in enumerate(folds):
        indices = np.random.default_rng(42 + i).permutation(train)
        cal, tr = indices[:20], indices[20:]
        pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), regressor)
        pipe.fit(X[tr], y[tr])
        residual = np.abs(pipe.predict(X[cal]) - y[cal])
        radius = np.sort(residual)[ceil(.90 * (len(cal) + 1)) - 1]
        errors.extend(abs(pipe.predict(X[test]) - y[test]))
        radii.extend([radius] * len(test))
    return np.asarray(errors), np.asarray(radii)


def main():
    records, _ = eyes_defy.load("india", held_out_ok=True, purpose="Hb and lighting cross-validation")
    assert len(set(r.subject for r in records)) == len(records)
    hb = np.array([r.hb for r in records])
    y = np.array([r.anemic for r in records])
    photos = [eyelid.to_work_size(cv2.imread(str(r.photo), cv2.IMREAD_REDUCED_COLOR_4)) for r in records]
    model = AnemiaModel.load()
    folds = list(KFold(5, shuffle=True, random_state=42).split(hb))
    print("# Eyes-defy India development checks\n")
    print(f"Five-fold cross-validation on {len(records)} people, one photo each. No independent test set.")
    print("Reduced-size photos from the study camera. Results do not establish phone or webcam accuracy.\n")
    print("## Hemoglobin regression (g/dL)\n")
    print("Each training fold reserves 20 people for split conformal calibration at nominal 90% coverage.")
    print("Width is the full interval from lower to upper bound. All methods use the same splits.\n")
    print("| Model | Mean absolute error | Mean width | Coverage |")
    print("|---|---:|---:|---:|")
    original = [eyelid.analyse(p, check_quality=False) for p in photos]
    X = np.stack([features(r.image, r.mask) for r in original])
    for name, reg in [('Training median', DummyRegressor(strategy='median')), ('Ridge', Ridge(alpha=10)),
                      ('Random forest', RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=42))]:
        error, radius = interval_errors(X, hb, folds, reg)
        print(f"| {name} | {error.mean():.2f} | {2*radius.mean():.2f} | {(error<=radius).mean():.1%} |")
    print("\n## Sensitivity to simulated lighting\n")
    print("India-only classifiers use identical splits with thresholds chosen inside training folds.")
    print("Raw uses 7 features. Extended adds both sclera and reddest-pixel features.")
    print("Flips compare each classifier to its own original decision on the same photo.")
    print("The last columns apply the existing app colour limits, developed using these photos.")
    print("These are stability checks, not estimates of diagnostic accuracy or of pigmentation.\n")
    print("| Light | Usable crops | Raw flips | Extended flips | Extended accepted | Accepted flips |")
    print("|---|---:|---:|---:|---:|---:|")
    models = []
    for n in (len(BASE_FEATURES), X.shape[1]):
        runs = []
        for i, (tr, te) in enumerate(folds):
            t = pick_threshold(X[tr,:n], y[tr], i)
            clf = fit(X[tr,:n], y[tr])
            runs.append((te, clf, t, clf.predict_proba(X[te,:n])[:,1] >= t))
        models.append((n, runs))
    for name, gain in {**LIGHTS, 'dim x0.7': (.7,) * 3}.items():
        changed, valid, accepted = X.copy(), np.zeros(len(X), bool), np.zeros(len(X), bool)
        for j, p in enumerate(photos):
            r = eyelid.analyse(np.clip(p * np.array(gain), 0, 255).astype(np.uint8))
            if not r.ok:
                continue
            x = features(r.image, r.mask)
            if x is None:
                continue
            changed[j], valid[j] = x, True
            accepted[j] = not model.colour_problem(x, r.image, r.mask)
        counts = []
        for n, runs in models:
            flips = np.zeros(len(X), bool)
            for te, clf, t, before in runs:
                flips[te] = (clf.predict_proba(changed[te,:n])[:,1] >= t) != before
            counts.append((flips & valid).sum())
        print(f"| {name} | {valid.sum()} | {counts[0]} | {counts[1]} | {accepted.sum()} | {(accepted & flips).sum()} |")


if __name__ == "__main__":
    main()
