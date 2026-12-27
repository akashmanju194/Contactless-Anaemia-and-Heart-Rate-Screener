"""What does the app answer when the same eyelid is photographed in other light?

    python -m eval.eyelid_light          # -> results/eyelid_light.md  (about a minute)

Each India photo is re-lit (scaling amounts of light per colour channel, or changing the camera's tone
curve or colour strength), then goes through the app's own steps: find the eyelid, check the light, judge.
Models are trained on the ORIGINAL photos of other people only (5-fold by person, 3 shuffles), then judge
the re-lit photo of someone they never saw. Compared:
    before   the 13-feature model, no answer if the light check fails (the app until 27 December 2026)
    now      the same, but if the light check fails, a light-corrected photo and its own model
Limits: re-lighting is simulated; the light check's limits come from all study photos.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold

from eval.anemia_india import fit, pick_threshold
from eval.datasets import eyes_defy
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.features import from_linear, to_linear
from tracks.hemoglobin.model import AnemiaModel, features

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 3


def light(*bgr):
    return lambda i: from_linear(to_linear(i) * np.array(bgr))


def tone(g):
    return lambda i: (255 * (i / 255.0) ** g + 0.5).astype(np.uint8)


def strength(s):
    def f(i):
        grey = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)[..., None].astype(float)
        return np.clip(grey + s * (i - grey) + 0.5, 0, 255).astype(np.uint8)
    return f


def webcam(i):
    """Cool light, washed-out colour, 140 px of real detail, sensor noise."""
    x = strength(.85)(light(1.15, 1, .88)(i))
    h, w = x.shape[:2]
    x = cv2.resize(cv2.resize(x, (140, round(h * 140 / w)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(x + np.random.default_rng(1).normal(0, 4, x.shape), 0, 255).astype(np.uint8)


LIGHTS = {"as photographed (study lamp)": lambda i: i, "daylight, slightly cool": light(1.15, 1, .9),
          "daylight, cool": light(1.35, 1, .8), "warm room lamp": light(.7, 1, 1.15), "very warm lamp": light(.45, .95, 1.3),
          "greenish tube light": light(.95, 1.12, .93), "half the light": light(.5, .5, .5),
          "40% more light": light(1.4, 1.4, 1.4), "flatter camera contrast": tone(.85), "harder camera contrast": tone(1.2),
          "weaker camera colour": strength(.85), "stronger camera colour": strength(1.2), "laptop webcam (imitated)": webcam}


def load(kind):
    cv2.setNumThreads(1)
    recs = eyes_defy.load(kind, **(dict(held_out_ok=True, purpose="light test, CV on training data") if kind == "india" else {}))[0]
    return [(eyelid.to_work_size(cv2.imread(str(r.photo), cv2.IMREAD_REDUCED_COLOR_4)), r.anemic) for r in recs]


def look(img):
    """Per light: None (no eyelid) or (features, light ok?, corrected features or None)."""
    model, out = AnemiaModel.load(), {}
    for name, f in LIGHTS.items():
        r = eyelid.analyse(f(img), check_quality=name != next(iter(LIGHTS)))
        if not r.ok:
            out[name] = None
            continue
        j = model.judge(r.image, r.mask)
        out[name] = (features(r.image, r.mask), j.route, model.corrected.features(r.image, r.mask))
    return out


def plain(img):
    r = eyelid.analyse(img, check_quality=False)
    return features(r.image, r.mask)


def main() -> None:
    first = next(iter(LIGHTS))
    with ProcessPoolExecutor(6) as ex:
        india, italy = ex.map(load, ("india", "italy"))
        seen = list(ex.map(look, [i for i, _ in india], chunksize=4))
        X_it = np.array(list(ex.map(plain, [i for i, _ in italy], chunksize=8)))
    y, y_it = (np.array([a for _, a in g]).astype(int) for g in (india, italy))
    Xd, Xc = np.array([s[first][0] for s in seen]), np.array([s[first][2] for s in seen])
    tally = {n: {"before": [], "now": [], "raw": []} for n in LIGHTS}      # (answer, truth, answer in study light)
    for rep in range(REPEATS):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(Xd, y)):
            seed = 100 * rep + k
            d, c = fit(Xd[tr], y[tr], X_it, y_it), fit(Xc[tr], y[tr])
            td, tc = pick_threshold(Xd[tr], y[tr], seed, X_it, y_it), pick_threshold(Xc[tr], y[tr], seed)
            yes = lambda m, t, x: bool(m.predict_proba(x[None])[0, 1] >= t)
            for i in te:
                base = yes(d, td, Xd[i])
                for n in LIGHTS:
                    s = seen[i][n]
                    raw = None if s is None else yes(d, td, s[0])
                    before = raw if s is not None and s[1] == "direct" else None
                    now = before if before is not None or s is None or s[1] == "" else yes(c, tc, s[2])
                    for key, v in (("before", before), ("now", now), ("raw", raw)):
                        tally[n][key].append((v, y[i], base))
    lines = ["# Eyelid check in different light", "",
             f"{len(y)} Indian participants ({y.sum()} anemic). Simulated light changes on study photos; people the models never "
             f"saw (5-fold cross-validation by person, {REPEATS} shuffles). There is no independent Indian test set.", "",
             "**Before**: no answer when the photo's light is unlike the study's. **Now**: such photos are corrected using the eye "
             "white and judged by a second model trained on corrected photos.", "",
             "| light | answered before | answered now | finds anemic, now | clears healthy, now | answer differs from study light, now | (if the check were simply switched off) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for n in LIGHTS:
        def stats(key):
            v = [(a, t, b) for a, t, b in tally[n][key] if a is not None]
            pos, neg = [a for a, t, _ in v if t], [a for a, t, _ in v if not t]
            return (100 * len(v) / len(tally[n][key]), 100 * np.mean(pos) if pos else np.nan,
                    100 - 100 * np.mean(neg) if neg else np.nan, 100 * np.mean([a != b for a, _, b in v]) if v else np.nan)
        b, w, r = stats("before"), stats("now"), stats("raw")
        lines.append(f"| {n} | {b[0]:.0f}% | {w[0]:.0f}% | {w[1]:.0f}% | {w[2]:.0f}% | {w[3]:.0f}% | {r[3]:.0f}% |")
    m = AnemiaModel.load().corrected.info
    lines += ["", f"The light-corrected model on its own (study light): finds {m['cv_sensitivity']}%, clears {m['cv_specificity']}%, "
              f"AUC {m['cv_auc']}. That is weaker than the main model (88.6%, 33.3%, 0.68), so the app says when it was used.", "",
              "The correction undoes the colour and brightness of the light. It cannot undo a camera's own contrast and colour "
              "processing: washed-out colour (weaker colour, webcam rows) looks like a pale eyelid, so nearly everyone is flagged. "
              "A phone close-up is a fairer test than a laptop webcam."]
    (ROOT / "results" / "eyelid_light.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
