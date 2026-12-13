"""Train and fairly test the anemia model on Eyes-defy India (user decision 2026-12-13:
India is now training data; SEWA is no longer awaited).

    python -m eval.anemia_india

Fair test = cross-validation by person: split the 93 people into 5 groups,
train on 4, test on the 5th, rotate; repeat with 10 different shuffles.
Every person is tested only by models that never saw them. (One photo per person.)

Missing an anemic person is worse than a false alarm, so the cut-off is set to
catch ~90% of anemic people. It is chosen INSIDE each training part (by an inner
5-fold split), never by looking at the test part.

Two ways to get the inner-eyelid pixels:
    auto   our colour method (tracks/hemoglobin/eyelid.py) on the photo, as the app does
    expert the hand-drawn palpebral outline that comes with the dataset (upper bound)
The app uses "auto", so its model is trained on "auto" features (fixed beforehand).

Writes results/anemia_india.md (+ .csv) and models/anemia_model.json (gitignored).
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.datasets import eyes_defy
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import FEATURES, AnemiaModel, features

ROOT = Path(__file__).resolve().parents[1]
TARGET_SENS = 0.90
REPEATS, FOLDS = 10, 5


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def pick_threshold(X, y, seed) -> float:
    """Highest cut-off that still flags >= TARGET_SENS of anemic people, using inner out-of-fold predictions."""
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[te] = new_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(np.quantile(oof[y == 1], 1 - TARGET_SENS))


def cross_validate(X, y):
    rows = []
    for rep in range(REPEATS):
        prob, pred = np.zeros(len(y)), np.zeros(len(y), int)
        for k, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(X, y)):
            thr = pick_threshold(X[tr], y[tr], seed=100 * rep + k)
            prob[te] = new_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            pred[te] = prob[te] >= thr
        rows.append(dict(sens=100 * pred[y == 1].mean(), spec=100 * (1 - pred[y == 0]).mean(),
                         auc=roc_auc_score(y, prob), flagged=100 * pred.mean()))
    return {k: (np.mean([r[k] for r in rows]), np.min([r[k] for r in rows]), np.max([r[k] for r in rows]))
            for k in rows[0]}


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.logical_and(a, b).sum() / s if s else 1.0


def expert_mask(png: Path, shape) -> np.ndarray | None:
    m = eyes_defy.read_cutout(png) if png and png.exists() else None
    if m is None:
        return None
    mk = eyes_defy.cutout_mask(m).astype(np.uint8)
    return cv2.resize(mk, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def main() -> None:
    recs, skipped = eyes_defy.load("india", held_out_ok=True,
                                   purpose="training + person-level CV (user decision 2026-12-13)")
    X_auto, X_exp, y, dices, dices_fp, fails, quality = [], [], [], [], [], [], []
    for r in recs:
        photo = cv2.imread(str(r.photo), cv2.IMREAD_REDUCED_COLOR_4)
        res = eyelid.analyse(photo, check_quality=False)
        quality.append(eyelid.analyse(photo).ok)
        f_auto = features(res.image, res.mask)
        cut, m = r.palpebral_pixels()
        f_exp = features(cut, m)
        if f_auto is None or f_exp is None:
            fails.append(r.subject)
            continue
        X_auto.append(f_auto)
        X_exp.append(f_exp)
        y.append(r.anemic)
        pm = expert_mask(r.palpebral, res.mask.shape)
        fp = expert_mask(r.palpebral.with_name(r.palpebral.name.replace("_palpebral", "_forniceal_palpebral")),
                         res.mask.shape)
        if pm is not None:
            dices.append(dice(res.mask, pm))
        if fp is not None:
            dices_fp.append(dice(res.mask, fp))
    X_auto, X_exp, y = np.array(X_auto), np.array(X_exp), np.array(y)
    print(f"{len(y)} people ({y.sum()} anemic); skipped {len(skipped)} by loader, {len(fails)} with no region: {fails}")
    print(f"auto region vs expert outline: Dice palpebral {np.median(dices):.2f}, "
          f"palpebral+forniceal {np.median(dices_fp):.2f} (median); photos passing the quality check "
          f"{100 * np.mean(quality):.0f}%")

    results = {"auto (as the app does)": cross_validate(X_auto, y),
               "expert outline (upper bound)": cross_validate(X_exp, y)}
    for k, v in results.items():
        print(f"{k:30s} sens {v['sens'][0]:.1f} ({v['sens'][1]:.0f}-{v['sens'][2]:.0f})  "
              f"spec {v['spec'][0]:.1f} ({v['spec'][1]:.0f}-{v['spec'][2]:.0f})  AUC {v['auc'][0]:.2f}")

    # final model for the app: all India people, auto features, cut-off from out-of-fold predictions
    thr = pick_threshold(X_auto, y, seed=0)
    final = new_model().fit(X_auto, y)
    a = results["auto (as the app does)"]
    AnemiaModel.from_sklearn(final, thr, info=dict(
        trained_on=f"Eyes-defy India, {len(y)} people ({int(y.sum())} anemic), auto inner-eyelid region",
        cv_sensitivity=round(a["sens"][0], 1), cv_specificity=round(a["spec"][0], 1),
        cv_auc=round(a["auc"][0], 2), target_sensitivity=TARGET_SENS)).save()
    print(f"saved models/anemia_model.json (cut-off {thr:.3f})")

    n, na = len(y), int(y.sum())
    lines = [
        "# Anemia model — Eyes-defy India, cross-validated by person",
        "",
        f"{n} people, {na} anemic (WHO cut-offs by age and sex), one photo each. 5-fold cross-validation by "
        f"person, repeated {REPEATS} times; mean (lowest–highest repeat). Cut-off chosen inside each training "
        f"part to catch ~{TARGET_SENS:.0%} of anemic people. Model: logistic regression on {len(FEATURES)} "
        f"colour-ratio features ({', '.join(FEATURES)}).",
        "",
        "| inner-eyelid pixels from | finds anemic people (sensitivity) | says healthy people are fine (specificity) | % of everyone flagged | AUC |",
        "|---|---|---|---|---|",
    ]
    for k, v in results.items():
        lines.append(f"| {k} | {v['sens'][0]:.1f}% ({v['sens'][1]:.0f}–{v['sens'][2]:.0f}) | "
                     f"{v['spec'][0]:.1f}% ({v['spec'][1]:.0f}–{v['spec'][2]:.0f}) | {v['flagged'][0]:.0f}% | "
                     f"{v['auc'][0]:.2f} ({v['auc'][1]:.2f}–{v['auc'][2]:.2f}) |")
    lines += [f"| flag everyone (baseline) | 100% | 0% | 100% | 0.50 |", "",
              f"Auto region vs the expert outline (Dice, median): palpebral {np.median(dices):.2f}, "
              f"palpebral + forniceal {np.median(dices_fp):.2f}.",
              "",
              "Caveats: (1) small data (93 people) — expect a few % to change with new data. (2) Photos were taken "
              "with a phone macro attachment and its own LED; the webcam sees a smaller, differently lit eyelid, "
              "so these numbers are an upper bound for the app until it is checked against blood tests. "
              "(3) India is no longer an untouched test set; there is no independent Indian test set now."]
    (ROOT / "results" / "anemia_india.md").write_text("\n".join(lines) + "\n")
    with (ROOT / "results" / "anemia_india.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pixels", "sens_mean", "sens_min", "sens_max", "spec_mean", "spec_min", "spec_max", "auc_mean"])
        for k, v in results.items():
            w.writerow([k, *(round(x, 1) for x in v["sens"]), *(round(x, 1) for x in v["spec"]), round(v["auc"][0], 3)])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
