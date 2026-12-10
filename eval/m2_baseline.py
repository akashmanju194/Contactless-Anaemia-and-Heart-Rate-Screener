"""M2 baseline: anemia from conjunctiva colour features (Ghana dataset).

    python -m eval.m2_baseline

The Ghana download has NO haemoglobin values, only an anemic / non-anemic
label per image, so this is a classification baseline (MAE in g/dL cannot
be measured on it). "Linear regression" becomes its classification
counterpart, logistic regression.

Protocol (nothing tuned; library defaults):
- original images only (augmented rotations/flips excluded), see eval/datasets/ghana.py
- 5-fold cross-validation split by patient group (StratifiedGroupKFold),
  repeated with 5 different shuffles; we report mean +- SD over the repeats
- models: logistic regression (standardised features), random forest (300 trees)
- baselines: always predict the majority class; and a "shortcut check"
  using only image size (if size alone predicts the label, the classes were
  photographed/cropped differently and colour results may be inflated)
- for contrast, a deliberately WRONG protocol: all 4,262 files incl.
  augmented copies, random split. The gap shows how leakage inflates results.

Outputs: results/m2_baseline.csv, results/m2_baseline.md
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.datasets import ghana
from tracks.hemoglobin.features import conjunctiva_features, crop_mask, feature_names

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 5
NEAR_DUP = 0.15   # standardised colour-feature distance; ~1/4 of the median nearest-neighbour gap


def merge_near_duplicates(X, groups, thr=NEAR_DUP):
    """Put images with almost identical colour features into one CV group
    (likely repeat photos of the same eye). Uses no labels."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    parent = {gg: gg for gg in set(groups)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
    for i, j in zip(*np.where(np.triu(D < thr, 1))):
        parent[find(groups[i])] = find(groups[j])
    return np.array([find(gg) for gg in groups])


def extract(items):
    X, S, y, g, n_small = [], [], [], [], 0
    for it in items:
        img = cv2.imread(str(it.path))
        mask = crop_mask(img)
        if mask.sum() < 50:                    # thin crops: erosion removes too much
            mask, n_small = crop_mask(img, erode_px=0), n_small + 1
        f = conjunctiva_features(img, mask)
        if f is None:
            continue
        X.append(f)
        S.append([img.shape[0], img.shape[1], img.shape[0] * img.shape[1], mask.sum()])
        y.append(it.anemic)
        g.append(it.group)
    return np.array(X), np.array(S, float), np.array(y), np.array(g), n_small


def models():
    return {
        "logistic regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random forest": lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1),
    }


def scores(y, prob):
    pred = (prob >= 0.5).astype(int)
    tp = np.sum((pred == 1) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    sens = tp / max(np.sum(y == 1), 1); spec = tn / max(np.sum(y == 0), 1)
    auc = roc_auc_score(y, prob) if len(set(prob)) > 1 else 0.5
    return dict(sensitivity=100 * sens, specificity=100 * spec, accuracy=100 * np.mean(pred == y),
                balanced_acc=50 * (sens + spec), auc=auc)


def cross_validate(make, X, y, groups=None, seed=0):
    prob = np.zeros(len(y))
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if groups is not None
          else StratifiedKFold(5, shuffle=True, random_state=seed))
    for tr, te in cv.split(X, y, groups):
        m = make(seed).fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return scores(y, prob)


def repeated(make, X, y, groups=None):
    runs = [cross_validate(make, X, y, groups, s) for s in range(REPEATS)]
    return {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}


def main() -> None:
    orig = ghana.load()
    X, S, y, g, n_small = extract(orig)
    g_name = g
    g = merge_near_duplicates(X, g_name)
    print(f"originals: {len(y)} images, {len(set(g_name))} name groups -> {len(set(g))} after merging near-duplicates, anemic {y.sum()}, non-anemic {len(y) - y.sum()}"
          f" ({n_small} thin crops used without edge erosion)")

    rows = []
    maj = int(y.mean() >= 0.5)
    rows.append(dict(protocol="grouped 5-fold, strict groups", model=f"majority class (always '{'anemic' if maj else 'non-anemic'}')",
                     features="none", **{k: (v, 0.0) for k, v in scores(y, np.full(len(y), float(maj))).items()}))
    for name, make in models().items():
        rows.append(dict(protocol="grouped 5-fold, strict groups", model=name, features="colour (26)", **repeated(make, X, y, g)))
        print("  colour", name, {k: round(v[0], 2) for k, v in rows[-1].items() if isinstance(v, tuple)})
    rows.append(dict(protocol="grouped by file number only (no near-dup merge)", model="random forest", features="colour (26)",
                     **repeated(models()["random forest"], X, y, g_name)))
    print("  RF, name groups only", {k: round(v[0], 2) for k, v in rows[-1].items() if isinstance(v, tuple)})
    rows.append(dict(protocol="grouped 5-fold, strict groups", model="random forest", features="image size only (shortcut check)",
                     **repeated(models()["random forest"], S, y, g)))
    print("  size-only RF", {k: round(v[0], 2) for k, v in rows[-1].items() if isinstance(v, tuple)})

    allimgs = ghana.load(originals_only=False)
    Xa, _, ya, _, _ = extract(allimgs)
    rows.append(dict(protocol="WRONG: random 5-fold, all files incl. augmented", model="random forest", features="colour (26)",
                     **repeated(models()["random forest"], Xa, ya, None)))
    print("  leaky RF", {k: round(v[0], 2) for k, v in rows[-1].items() if isinstance(v, tuple)})

    # most useful features (random forest impurity importance, fit on all originals)
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X, y)
    top = sorted(zip(feature_names(), rf.feature_importances_), key=lambda t: -t[1])[:6]
    means = {n: (X[y == 1, i].mean(), X[y == 0, i].mean()) for i, n in enumerate(feature_names())}

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    keys = ["sensitivity", "specificity", "accuracy", "balanced_acc", "auc"]
    with (res / "m2_baseline.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "protocol", "model", "features"] + [f"{k}_{s}" for k in keys for s in ("mean", "sd")])
        for r in rows:
            w.writerow(["ghana", r["protocol"], r["model"], r["features"]]
                       + [round(x, 3) for k in keys for x in r[k]])

    fmt = lambda v, k: f"{v[0]:.2f} ± {v[1]:.2f}" if k == "auc" else f"{v[0]:.1f} ± {v[1]:.1f}"
    md = ["# M2 baseline — anemia from conjunctiva colour (Ghana dataset)", "",
          f"- Data: {len(y)} distinct photos ({y.sum()} anemic, {len(y) - y.sum()} non-anemic) out of {len(allimgs)} files; "
          "the rest are rotated/flipped copies or the same crop under another name (found by pixel fingerprint, "
          "not by file name). The dataset page reports 710 originals; only 514 distinct photos are in the download. "
          "Children aged 5 and under, 10 hospitals in Ghana.",
          f"- Patient groups: {len(set(g_name))} from file numbers, merged to {len(set(g))} by putting images with "
          f"near-identical colour features (distance < {NEAR_DUP}) together — likely repeat photos of one eye. "
          "No patient IDs exist in the download, so this is a best guess, erring on the strict side.",
          "- Labels only: the page says Hb, age and sex were recorded, but no such file is in the download, so no MAE "
          "in g/dL. The Hb cut-off behind the labels is not stated (WHO for under-5s is Hb < 11 g/dL).",
          f"- 5-fold CV split by these groups, repeated {REPEATS}× with different shuffles: mean ± SD. "
          "Anemic = positive class. Threshold 0.5, nothing tuned.", "",
          "| protocol | model | features | sensitivity % | specificity % | accuracy % | balanced acc % | AUC |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['protocol']} | {r['model']} | {r['features']} | " + " | ".join(fmt(r[k], k) for k in keys) + " |")
    md += ["", "Most informative features (random forest importance) and their means, anemic vs non-anemic:", ""]
    md += [f"- {n}: importance {imp:.3f}; anemic {means[n][0]:.2f} vs non-anemic {means[n][1]:.2f}" for n, imp in top]
    md += ["", "ImageHB sample (26 children, Hb 8.1–14.3 g/dL): has Hb, but eye photos are uncropped "
           "(no conjunctiva masks in the sample), so it needs segmentation first (M3). Too small for training; "
           f"mean-prediction baseline MAE (leave-one-out) = {imagehb_baseline():.2f} g/dL is the bar to beat."]
    (res / "m2_baseline.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def imagehb_baseline() -> float:
    p = ROOT / "data" / "imagehb_sample" / "DATASAMPLE.csv"
    if not p.exists():
        return float("nan")
    with p.open(encoding="utf-8") as f:
        hb = np.array([float(r["Haemoglobin (gm/dL)"]) for r in csv.DictReader(f)])
    loo = np.array([np.delete(hb, i).mean() for i in range(len(hb))])
    return float(np.abs(hb - loo).mean())


if __name__ == "__main__":
    main()
