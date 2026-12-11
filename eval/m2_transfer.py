"""M2 transfer test: do conjunctiva-colour models work on other people/cameras?

    python -m eval.m2_transfer --no-india     # development: training data only
    python -m eval.m2_transfer                # final run, includes held-out India

Everything below is fixed BEFORE India is loaded (library defaults, nothing
tuned, threshold 0.5 / WHO cut-offs). India is only predicted, never fitted.

A. Ghana -> Eyes-defy. Classifiers trained on all 514 distinct Ghana photos
   (children <= 5, Ghanaian hospitals, phone camera, label only) predict
   P(anemic) for Italy and India adults (Samsung S6 + LED attachment).
   Truth = WHO cut-off on lab Hb (women < 12, men < 13 g/dL).
B. Italy in-domain Hb regression: 5-fold CV (one photo per patient, so
   folds are split by patient), repeated 5x. MAE in g/dL vs predicting the
   mean; anemia call = predicted Hb below the person's WHO cut-off.
C. Italy -> India: regressors fitted on all Italy subjects predict India Hb.

Outputs: results/m2_transfer.csv, results/m2_transfer.md
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.datasets import eyes_defy, ghana
from eval.m2_baseline import extract as extract_ghana
from tracks.hemoglobin.features import conjunctiva_features

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 5


def eye_features(recs):
    X, keep = [], []
    for r in recs:
        img, mask = r.palpebral_pixels()
        f = conjunctiva_features(img, mask)
        if f is not None:
            X.append(f)
            keep.append(r)
    return np.array(X), keep


def cls_scores(y, prob, hb):
    pred = (prob >= 0.5).astype(int)
    pos, neg = y == 1, y == 0
    rho = spearmanr(prob, hb).statistic if len(set(prob)) > 1 else float("nan")
    return dict(n=len(y), n_anemic=int(pos.sum()),
                sensitivity=100 * pred[pos].mean() if pos.any() else np.nan,
                specificity=100 * (1 - pred[neg]).mean() if neg.any() else np.nan,
                pct_called_anemic=100 * pred.mean(),
                auc=roc_auc_score(y, prob) if pos.any() and neg.any() and len(set(prob)) > 1 else np.nan,
                spearman_vs_hb=rho)


def reg_scores(hb, pred, thr):
    y, yp = hb < thr, pred < thr
    return dict(n=len(hb), n_anemic=int(y.sum()), mae=np.abs(pred - hb).mean(), bias=(pred - hb).mean(),
                sensitivity=100 * yp[y].mean() if y.any() else np.nan,
                specificity=100 * (~yp[~y]).mean() if (~y).any() else np.nan,
                pearson_r=np.corrcoef(pred, hb)[0, 1] if np.std(pred) > 0 else np.nan)


CLASSIFIERS = {
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random forest": lambda: RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
}
REGRESSORS = {
    "mean Hb (baseline)": None,
    "linear regression": lambda s: make_pipeline(StandardScaler(), LinearRegression()),
    "random forest": lambda s: RandomForestRegressor(n_estimators=300, random_state=s, n_jobs=-1),
}


def fit_predict_reg(name, Xtr, ytr, Xte, seed=0):
    if REGRESSORS[name] is None:
        return np.full(len(Xte), ytr.mean())
    return REGRESSORS[name](seed).fit(Xtr, ytr).predict(Xte)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-india", action="store_true", help="development run without the held-out set")
    args = ap.parse_args()

    # ---------- training data
    Xg, _, yg, _, _ = extract_ghana(ghana.load())
    italy, skipped_it = eyes_defy.load("italy")
    Xi, italy = eye_features(italy)
    hb_i = np.array([r.hb for r in italy]); thr_i = np.array([r.who_threshold for r in italy])
    y_i = (hb_i < thr_i).astype(int)
    print(f"Ghana {len(yg)} photos | Italy {len(italy)} subjects ({y_i.sum()} anemic)")

    ghana_models = {n: make().fit(Xg, yg) for n, make in CLASSIFIERS.items()}
    italy_models = {n: (make(0).fit(Xi, hb_i) if make else None) for n, make in REGRESSORS.items()}

    # ---------- held-out data, loaded only after all models above are fitted
    test_sets = {"Italy": (Xi, italy, hb_i, thr_i, y_i)}
    # Italy confound: subjects 1-31 are an earlier acquisition batch holding
    # 21 of the 23 anemic patients; report each batch separately as well.
    early = np.array([r.number <= 31 for r in italy])
    for name, m in (("Italy #1-31 (early batch)", early), ("Italy #32+ (later batch)", ~early)):
        test_sets[name] = (Xi[m], [r for r, k in zip(italy, m) if k], hb_i[m], thr_i[m], y_i[m])
    skipped_in = []
    if not args.no_india:
        india, skipped_in = eyes_defy.load("india", held_out_ok=True, purpose="m2_transfer final evaluation")
        Xn, india = eye_features(india)
        hb_n = np.array([r.hb for r in india]); thr_n = np.array([r.who_threshold for r in india])
        test_sets["India"] = (Xn, india, hb_n, thr_n, (hb_n < thr_n).astype(int))
        print(f"India {len(india)} subjects ({test_sets['India'][4].sum()} anemic) -- held-out, prediction only")

    rows = []
    # A. Ghana -> Italy / India
    for country, (X, recs, hb, thr, y) in test_sets.items():
        if country != "India" and not country.startswith("Italy"):
            continue
        rows.append(dict(experiment="A: Ghana-trained classifier", test_on=country, model="always 'non-anemic' (baseline)",
                         **cls_scores(y, np.zeros(len(y)), hb)))
        for n, m in ghana_models.items():
            rows.append(dict(experiment="A: Ghana-trained classifier", test_on=country, model=n,
                             **cls_scores(y, m.predict_proba(X)[:, 1], hb)))

    # B. Italy cross-validation (Hb regression)
    for n in REGRESSORS:
        runs = []
        for s in range(REPEATS):
            pred = np.zeros(len(hb_i))
            for tr, te in KFold(5, shuffle=True, random_state=s).split(Xi):
                pred[te] = fit_predict_reg(n, Xi[tr], hb_i[tr], Xi[te], s)
            runs.append(reg_scores(hb_i, pred, thr_i))
        mean = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0]}
        sd = {f"{k}_sd": float(np.nanstd([r[k] for r in runs])) for k in ("mae", "sensitivity", "specificity")}
        rows.append(dict(experiment="B: Italy 5-fold CV (Hb regression)", test_on="Italy (CV)", model=n, **mean, **sd))

    # C. Italy -> India
    if "India" in test_sets:
        Xn, _, hb_n, thr_n, _ = test_sets["India"]
        for n, m in italy_models.items():
            pred = np.full(len(hb_n), hb_i.mean()) if m is None else m.predict(Xn)
            rows.append(dict(experiment="C: Italy-trained Hb regression", test_on="India", model=n,
                             **reg_scores(hb_n, pred, thr_n)))

    tag = "m2_transfer_dev" if args.no_india else "m2_transfer"
    out = (ROOT / "eval" / "logs" if args.no_india else ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (out / f"{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    def fmt(v, d=1):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))

    md = ["# M2 transfer — conjunctiva colour models on Eyes-defy-anemia (Italy, India)", "",
          "Nothing tuned; all models fixed before India was loaded. India is a held-out test set "
          "(prediction only). Anemia truth = WHO cut-off on lab Hb (women < 12, men < 13 g/dL).", "",
          f"Italy: {len(italy)} usable subjects ({y_i.sum()} anemic); skipped: " + "; ".join(skipped_it) + "."]
    if "India" in test_sets:
        md.append(f"India: {len(test_sets['India'][1])} usable subjects ({test_sets['India'][4].sum()} anemic); skipped: "
                  + ("; ".join(skipped_in) or "none") + ".")
    md += ["", "## A. Trained on Ghana (children, labels only), tested on adults", "",
           "| test on | model | n | anemic | sensitivity % | specificity % | % called anemic | AUC | Spearman(P, Hb) |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['test_on']} | {r['model']} | {r['n']} | {r['n_anemic']} | {fmt(r['sensitivity'])} | {fmt(r['specificity'])} | "
           f"{fmt(r['pct_called_anemic'])} | {fmt(r['auc'], 2)} | {fmt(r['spearman_vs_hb'], 2)} |"
           for r in rows if r["experiment"].startswith("A")]
    from sklearn.model_selection import cross_val_predict
    pb = cross_val_predict(CLASSIFIERS["logistic regression"](), Xi, early.astype(int),
                           cv=KFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    md += ["", f"**Italy confound:** subjects #1-31 are an earlier batch (different file naming and mask style) holding "
           f"{y_i[early].sum()} of the {y_i.sum()} anemic patients; colour features alone separate the two batches with "
           f"AUC {roc_auc_score(early, pb):.2f}. So Italy-wide numbers partly measure the batch, not only anemia. "
           "The per-batch rows above show the within-batch signal."]
    md += ["", f"## B. Italy, 5-fold cross-validation by patient, repeated {REPEATS}× (Hb regression)", "",
           "| model | n | anemic | MAE g/dL | bias | sensitivity % | specificity % | Pearson r |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['model']} | {r['n']:.0f} | {r['n_anemic']:.0f} | {fmt(r['mae'], 2)} ± {fmt(r['mae_sd'], 2)} | {fmt(r['bias'], 2)} | "
           f"{fmt(r['sensitivity'])} | {fmt(r['specificity'])} | {fmt(r['pearson_r'], 2)} |"
           for r in rows if r["experiment"].startswith("B")]
    if "India" in test_sets:
        md += ["", "## C. Trained on all Italy, tested on held-out India (Hb regression)", "",
               "| model | n | anemic | MAE g/dL | bias | sensitivity % | specificity % | Pearson r |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['model']} | {r['n']} | {r['n_anemic']} | {fmt(r['mae'], 2)} | {fmt(r['bias'], 2)} | "
               f"{fmt(r['sensitivity'])} | {fmt(r['specificity'])} | {fmt(r['pearson_r'], 2)} |"
               for r in rows if r["experiment"].startswith("C")]
    (out / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
