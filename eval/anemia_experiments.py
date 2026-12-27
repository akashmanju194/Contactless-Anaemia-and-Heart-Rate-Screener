"""Timeboxed attempt (2026-12-13, 1 hour) to improve the anemia model. Compares, by the same
person-level cross-validation on Eyes-defy India as eval/anemia_india.py:

    1. the current model (7 colour features)             -> AUC and ROC curve
    2. + the reddest 5% of eyelid pixels                  ("top5")
       + eyelid colour relative to the eye white (sclera) ("sclera")
    3. + Italy photos as extra TRAINING data (tested on India people only)

    python -m eval.anemia_experiments

Rule fixed before running: the version with the highest mean cross-validated AUC wins.
Many versions are compared on the same 93 people, so the winner's numbers are a little
optimistic, and AUC differences under ~0.05 are within noise (see the report).

Writes results/anemia_experiments.md and results/anemia_roc.png (curves only, no photos).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.datasets import eyes_defy
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.features import (find_sclera, sclera_relative_features, sclera_relative_names,
                                        top_red_features, top_red_names)
from tracks.hemoglobin.model import BASE_FEATURES, base_features

ROOT = Path(__file__).resolve().parents[1]
REPEATS, FOLDS = 10, 5
FPR_GRID = np.linspace(0, 1, 101)
NAMES = BASE_FEATURES + top_red_names() + sclera_relative_names()
COLS = {
    "base": BASE_FEATURES,
    "base + top5": BASE_FEATURES + top_red_names(),
    "base + sclera": BASE_FEATURES + sclera_relative_names(),
    "base + top5 + sclera": NAMES,
    "relative only (top5 + sclera)": top_red_names() + sclera_relative_names(),
}


def new_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def extract(recs):
    X, y, found = [], [], []
    for r in recs:
        img = cv2.imread(str(r.photo), cv2.IMREAD_REDUCED_COLOR_4)
        res = eyelid.analyse(img, check_quality=False)
        f = base_features(res.image, res.mask)
        if f is None:
            continue
        scl = find_sclera(res.image, res.mask)
        X.append(np.concatenate([f, top_red_features(res.image, res.mask),
                                 sclera_relative_features(res.image, res.mask, scl)]))
        y.append(r.anemic)
        found.append(scl.sum() >= 30)
    return np.array(X), np.array(y), np.array(found)


def pick_threshold(X, y, target, seed, X_extra=None, y_extra=None):
    """Cut-off catching `target` of anemic people, from inner out-of-fold predictions (India part only)."""
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        Xt, yt = X[tr], y[tr]
        if X_extra is not None:
            Xt, yt = np.vstack([Xt, X_extra]), np.concatenate([yt, y_extra])
        oof[te] = new_model().fit(Xt, yt).predict_proba(X[te])[:, 1]
    return float(np.quantile(oof[y == 1], 1 - target))


def cross_validate(X, y, targets=(0.90,), X_extra=None, y_extra=None):
    """Mean over repeats of AUC, the ROC curve, and sens/spec at cut-offs chosen inside training parts."""
    aucs, tprs = [], []
    ops = {t: [] for t in targets}
    for rep in range(REPEATS):
        prob = np.zeros(len(y))
        preds = {t: np.zeros(len(y), int) for t in targets}
        for k, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(X, y)):
            Xt, yt = X[tr], y[tr]
            if X_extra is not None:
                Xt, yt = np.vstack([Xt, X_extra]), np.concatenate([yt, y_extra])
            prob[te] = new_model().fit(Xt, yt).predict_proba(X[te])[:, 1]
            for t in targets:
                thr = pick_threshold(X[tr], y[tr], t, 100 * rep + k, X_extra, y_extra)
                preds[t][te] = prob[te] >= thr
        aucs.append(roc_auc_score(y, prob))
        fpr, tpr, _ = roc_curve(y, prob)
        tprs.append(np.interp(FPR_GRID, fpr, tpr))
        for t in targets:
            p = preds[t]
            ops[t].append((100 * p[y == 1].mean(), 100 * (1 - p[y == 0]).mean()))
    tpr = np.mean(tprs, axis=0)
    tpr[0] = 0.0
    return dict(auc=np.mean(aucs), auc_lo=np.min(aucs), auc_hi=np.max(aucs), tpr=tpr,
                ops={t: np.mean(v, axis=0) for t, v in ops.items()})


def read_curve(tpr):
    """Operating points read off the mean ROC curve (for orientation only; uses all people)."""
    spec = 100 * (1 - FPR_GRID)
    sens = 100 * tpr
    out = {"sens at 50% spec": float(np.interp(0.5, FPR_GRID, tpr) * 100)}
    for s in (70, 80, 90):
        ok = sens >= s
        out[f"spec at {s}% sens"] = float(spec[ok].max()) if ok.any() else 0.0
    return out


def draw_roc(curves: dict, path: Path):
    W, H, m = 700, 600, 70
    img = np.full((H, W, 3), 255, np.uint8)
    x0, y0, side = m, H - m, min(W - m - 230, H - 2 * m - 20)

    def pt(fpr, tpr):
        return int(x0 + fpr * side), int(y0 - tpr * side)
    for g in np.linspace(0, 1, 6):
        cv2.line(img, pt(g, 0), pt(g, 1), (230, 230, 230), 1)
        cv2.line(img, pt(0, g), pt(1, g), (230, 230, 230), 1)
        cv2.putText(img, f"{g:.1f}", (pt(g, 0)[0] - 10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        cv2.putText(img, f"{g:.1f}", (x0 - 32, pt(0, g)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    cv2.rectangle(img, pt(0, 1), pt(1, 0), (120, 120, 120), 1)
    cv2.line(img, pt(0, 0), pt(1, 1), (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, "false alarms among healthy (1 - specificity)", (x0 + 20, H - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, "anemic people found (sensitivity)", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (40, 40, 40), 1, cv2.LINE_AA)
    colours = [(180, 110, 30), (40, 160, 240), (60, 160, 60), (40, 40, 200), (180, 90, 180), (120, 120, 120), (0, 0, 0)]
    for i, (name, (tpr, auc)) in enumerate(curves.items()):
        c = colours[i % len(colours)]
        pts = np.array([pt(f, t) for f, t in zip(FPR_GRID, tpr)], np.int32)
        cv2.polylines(img, [pts], False, c, 2, cv2.LINE_AA)
        ly = 90 + 30 * i
        cv2.line(img, (x0 + side + 12, ly - 4), (x0 + side + 30, ly - 4), c, 2)
        cv2.putText(img, f"{name}", (x0 + side + 34, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(img, f"AUC {auc:.2f}", (x0 + side + 34, ly + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (90, 90, 90), 1, cv2.LINE_AA)
    # the requested balance point: 70% sensitivity with 50% specificity
    cv2.circle(img, pt(0.5, 0.7), 5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "70% / 50% goal", pt(0.52, 0.66), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Eyes-defy India, CV by person (mean of 10 repeats)", (x0, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main() -> None:
    india, _ = eyes_defy.load("india", held_out_ok=True, purpose="anemia experiments, person-level CV (2026-12-13)")
    italy, _ = eyes_defy.load("italy")
    Xi, yi, fi = extract(india)
    Xt, yt, ft = extract(italy)
    print(f"India {len(yi)} ({yi.sum()} anemic), sclera found {fi.mean():.0%}; "
          f"Italy {len(yt)} ({yt.sum()} anemic), sclera found {ft.mean():.0%}")
    idx = {n: i for i, n in enumerate(NAMES)}

    rows, curves = [], {}
    for name, cols in COLS.items():
        c = [idx[n] for n in cols]
        r = cross_validate(Xi[:, c], yi)
        rows.append((name, "India", r))
        curves[name] = (r["tpr"], r["auc"])
        print(f"{name:32s} India only     AUC {r['auc']:.3f}  sens/spec@90 {r['ops'][0.9].round(1)}")
    for name in ("base", "base + top5 + sclera"):
        c = [idx[n] for n in COLS[name]]
        r = cross_validate(Xi[:, c], yi, X_extra=Xt[:, c], y_extra=yt)
        rows.append((name, "India + Italy", r))
        curves[f"{name} + Italy"] = (r["tpr"], r["auc"])
        print(f"{name:32s} India + Italy  AUC {r['auc']:.3f}  sens/spec@90 {r['ops'][0.9].round(1)}")

    # batch confound: can the features tell the two countries apart? (photos, not people, differ)
    Xb = np.vstack([Xi[:, :len(BASE_FEATURES)], Xt[:, :len(BASE_FEATURES)]])
    country = np.r_[np.zeros(len(yi)), np.ones(len(yt))]
    p = cross_val_predict(new_model(), Xb, country, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    country_auc = roc_auc_score(country, p)
    a_med = idx["a_median"]
    conf = dict(country_auc=country_auc,
                a_india=(Xi[yi == 0, a_med].mean(), Xi[yi == 1, a_med].mean()),
                a_italy=(Xt[yt == 0, a_med].mean(), Xt[yt == 1, a_med].mean()),
                prev=(100 * yi.mean(), 100 * yt.mean()))
    print(f"country from colour AUC {country_auc:.2f}; a_median healthy/anemic India {conf['a_india']}, "
          f"Italy {conf['a_italy']}")

    best_name, best_src, best = max(rows, key=lambda t: t[2]["auc"])
    c = [idx[n] for n in COLS[best_name]]
    kw = dict(X_extra=Xt[:, c], y_extra=yt) if best_src != "India" else {}
    honest = cross_validate(Xi[:, c], yi, targets=(0.90, 0.80, 0.70), **kw)
    base = rows[0][2]
    base_honest = cross_validate(Xi[:, [idx[n] for n in BASE_FEATURES]], yi, targets=(0.90, 0.80, 0.70))
    print(f"best: {best_name} ({best_src}) AUC {best['auc']:.3f}")

    draw_roc(curves, ROOT / "results" / "anemia_roc.png")
    L = ["# Anemia model — improvement attempts (2026-12-13, timeboxed to 1 hour)", "",
         f"Eyes-defy India: {len(yi)} people ({yi.sum()} anemic). 5-fold cross-validation by person, repeated "
         f"{REPEATS} times; AUC is the mean (lowest–highest repeat). With 93 people, AUC differences below "
         "~0.05 are within noise. Every version is tested on India people only; Italy is only ever added to "
         "the training part. Several versions were compared on the same people, so the best one's numbers "
         "are a little optimistic. ROC curves: `results/anemia_roc.png`.", "",
         "## 1. All versions (AUC: 0.5 = coin toss, 1.0 = perfect)", "",
         "| features | trained on | AUC | sens / spec at cut-off for 90% sens | spec at 70% sens (read off curve) | sens at 50% spec (read off curve) |",
         "|---|---|---|---|---|---|"]
    for name, src, r in rows:
        cv_ = read_curve(r["tpr"])
        s, sp = r["ops"][0.9]
        L.append(f"| {name} | {src} | {r['auc']:.2f} ({r['auc_lo']:.2f}–{r['auc_hi']:.2f}) | {s:.0f}% / {sp:.0f}% | "
                 f"{cv_['spec at 70% sens']:.0f}% | {cv_['sens at 50% spec']:.0f}% |")
    L += ["", f"Sclera found in {fi.mean():.0%} of India photos and {ft.mean():.0%} of Italy photos "
          "(missing values filled with the training median).", "",
          "## 2. Other cut-offs, chosen fairly (inside each training part)", "",
          "| model | aim: catch | finds anemic (sens) | says healthy are fine (spec) |", "|---|---|---|---|"]
    for lab, h in (("current (base, India)", base_honest), (f"best ({best_name}, {best_src})", honest)):
        for t in (0.90, 0.80, 0.70):
            s, sp = h["ops"][t]
            L.append(f"| {lab} | {t:.0%} | {s:.0f}% | {sp:.0f}% |")
    L += ["", "## 3. Italy batch check", "",
          f"A model can tell an Italy photo from an India photo by eyelid colour alone with AUC {country_auc:.2f} "
          "(1.0 = always). Mean eyelid redness (a* median, healthy / anemic): "
          f"India {conf['a_india'][0]:.1f} / {conf['a_india'][1]:.1f}, Italy {conf['a_italy'][0]:.1f} / "
          f"{conf['a_italy'][1]:.1f}. Anemic: India {conf['prev'][0]:.0f}%, Italy {conf['prev'][1]:.0f}%.", "",
          f"**Winner by the pre-set rule (highest mean AUC): {best_name}, trained on {best_src}, AUC "
          f"{best['auc']:.2f} (current model {base['auc']:.2f}).**"]
    (ROOT / "results" / "anemia_experiments.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
