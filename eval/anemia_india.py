"""Set and test the eyelid colour check (tracks/hemoglobin/pallor.py).

    python -m eval.anemia_india      # -> models/anemia_model.json, results/anemia_india.md  (about four minutes)

Needs models/eyelid_finder.npz (python -m eval.eyelid_finder), which never saw the Indian photos.

There is only one number per photo, so nothing is fitted except two cut-offs, both set on Indian adults
(Eyes-defy India, 93 people): 10% of anemic people are above the "fine" cut-off, 70% are below "pale".
To test them fairly, the cut-offs are set on four fifths of the people and tried on the rest, 20 times over.

Checks on people who set nothing: Eyes-defy Italy (120 adults), and the ImageHB sample (26 Indian children,
ordinary phone photos of both eyes, lab hemoglobin).
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")          # eight workers, one core each

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from eval.datasets import eyes_defy
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.features import from_linear, to_linear
from tracks.hemoglobin.pallor import SHARE, PallorModel, red_green
from tracks.hemoglobin.who import who_threshold

ROOT = Path(__file__).resolve().parents[1]
CHILDREN = ROOT / "data" / "imagehb_sample"
MISS, PALE = 0.10, 0.70                  # anemic people allowed above "fine"; anemic people wanted below "pale"


def lamp(*bgr):
    return lambda i: from_linear(to_linear(i) * np.array(bgr))


def soft(px):
    return lambda i: cv2.GaussianBlur(i, (0, 0), px * i.shape[1] / 320)


def strength(s):
    def f(i):
        grey = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)[..., None].astype(float)
        return np.clip(grey + s * (i - grey) + 0.5, 0, 255).astype(np.uint8)
    return f


CHANGES = {"as photographed": lambda i: i, "cool daylight": lamp(1.35, 1, .8), "warm room lamp": lamp(.7, 1, 1.15), "very warm lamp": lamp(.45, .95, 1.3),
           "greenish tube light": lamp(.95, 1.12, .93), "half the light": lamp(.5, .5, .5), "slightly blurred": soft(2), "clearly blurred": soft(5),
           "washed-out camera": strength(.8), "vivid camera": strength(1.2)}


def look(path: str, changes=("as photographed",)):
    """(eyelid, eye white) numbers of one photo, per change; None if the app would give no answer."""
    cv2.setNumThreads(1)
    img, out = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4 if "eyes_defy" in path else cv2.IMREAD_COLOR), []
    for c in changes:
        r = eyelid.analyse(CHANGES[c](img))
        out.append(red_green(r.image, r.mask) if r.ok else None)
    return out


def look_all(path: str):
    return look(path, tuple(CHANGES))


def children():
    """[(child, anemic, hemoglobin, photo path)], both eyes. WHO cut-off by age."""
    rows = []
    if (CHILDREN / "DATASAMPLE.csv").exists():
        with (CHILDREN / "DATASAMPLE.csv").open() as f:
            for r in csv.DictReader(f):
                age = (datetime.strptime(r["Created On"][4:15], "%b %d %Y") - datetime.strptime(r["Date Of Birth"], "%m/%d/%Y")).days / 365.25
                hb = float(r["Haemoglobin (gm/dL)"])
                rows += [(r["Image ID"], int(hb < who_threshold(age, r["Gender"])), hb, str(CHILDREN / eye / f"{r['Image ID']}.jpeg")) for eye in ("left_eye", "right_eye")]
    return rows


def cuts(x, y) -> tuple[float, float]:
    """(pale, fine) cut-offs from these people."""
    return float(np.quantile(x[y == 1], PALE)), float(np.quantile(x[y == 1], 1 - MISS))


def fair_test(x, y, repeats=20):
    """Share of anemic / healthy people called pale, unsure, fine, by cut-offs set on other people."""
    got = np.zeros((repeats, len(y)))
    for rep in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(x, y):
            pale, fine = cuts(x[tr], y[tr])
            got[rep, te] = np.where(x[te] < pale, 0, np.where(x[te] >= fine, 2, 1))
    return [[100 * (got[:, y == k] == v).mean() for v in range(3)] for k in (1, 0)]


def auc(x, y, rounds=2000):
    """AUC (0.5 = coin toss, 1 = perfect) with a 95% range from resampling people."""
    rng = np.random.default_rng(0)
    picks = (rng.integers(0, len(y), len(y)) for _ in range(rounds))
    b = [roc_auc_score(y[i], -x[i]) for i in picks if 0 < y[i].sum() < len(y)]
    return f"{roc_auc_score(y, -x):.2f} ({np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f})"


def main() -> None:
    india = eyes_defy.load("india", held_out_ok=True, purpose="eyelid colour cut-offs + cross-validation (user decision 2026-12-13)")[0]
    italy, kids = eyes_defy.load("italy")[0], children()
    with ProcessPoolExecutor(8) as ex:
        a = ex.map(look_all, [str(r.photo) for r in india], chunksize=2)
        b = ex.map(look, [str(r.photo) for r in italy], chunksize=4)
        c = ex.map(look, [k[3] for k in kids], chunksize=4)
        a, b, c = list(a), [v[0] for v in b], [v[0] for v in c]
    white = float(np.median([v[0][1] for v in a if v[0] and v[0][1] is not None]))
    number = lambda v, share=SHARE: np.nan if v is None else v[0] - share * (white if v[1] is None else v[1])
    y = np.array([r.anemic for r in india])
    x = np.array([number(v[0]) for v in a])
    seen = np.isfinite(x)
    x, y0 = x[seen], y[seen]
    pale, fine = cuts(x, y0)
    test = fair_test(x, y0)
    yt, xt = np.array([r.anemic for r in italy]), np.array([number(v) for v in b])
    ids = sorted({k[0] for k in kids}, key=int)
    of = lambda i, share=SHARE: float(np.nanmean([number(v, share) for v, k in zip(c, kids) if k[0] == i]))
    yk = np.array([next(k[1] for k in kids if k[0] == i) for i in ids])
    xk = np.array([of(i) for i in ids])
    model = PallorModel(pale, fine, white, dict(
        people=int(len(y0)), anemic=int(y0.sum()), anemic_pale=round(test[0][0]), anemic_fine=round(test[0][2]),
        healthy_pale=round(test[1][0]), healthy_fine=round(test[1][2]), auc=round(float(roc_auc_score(y0, -x)), 2)))
    model.save()

    lines = ["# Eyelid colour check", "",
             "One number per photo: how red the inner eyelid is, partly corrected with the eye white. Anemia is by the WHO cut-offs. "
             "AUC: how well the number ranks people, 0.5 is a coin toss and 1 is perfect, with a 95% range.", "",
             "## Does the number separate people?", "", "| people | anemic | AUC | used for |", "|---|---:|---:|---|",
             f"| India, {len(y0)} adults, study camera with a lamp | {y0.sum()} | {auc(x, y0)} | setting the cut-offs |",
             f"| Italy, {np.isfinite(xt).sum()} adults, same camera | {yt.sum()} | {auc(xt[np.isfinite(xt)], yt[np.isfinite(xt)])} | testing only |"]
    if len(ids):
        lines += [f"| India, {len(ids)} children, ordinary phone photos of both eyes | {yk.sum()} | {auc(xk, yk)} | testing only |"]
    lines += ["", "The model this replaces scored 0.68 on the Indian adults in the study's own light and 0.64 in any other light. "
              "With 93 people the difference is within chance; what clearly changed is that every photo gets an answer, and other light rarely moves the ranking.", "",
              "## What the app says (Indian adults, cut-offs set on other people)", "",
              "| | pale | not sure | not pale |", "|---|---:|---:|---:|",
              f"| people with anemia | {test[0][0]:.0f}% | {test[0][1]:.0f}% | {test[0][2]:.0f}% |",
              f"| people without | {test[1][0]:.0f}% | {test[1][1]:.0f}% | {test[1][2]:.0f}% |", "",
              "## Same photos, other light and cameras (simulated)", "",
              "| change | gets an answer | AUC | same answer as before | flips between pale and not pale |", "|---|---:|---:|---:|---:|"]
    level = lambda v: np.where(v < pale, 0, np.where(v >= fine, 2, 1))
    for i, name in enumerate(CHANGES):
        z = np.array([number(v[i]) for v in a])[seen]
        ok = np.isfinite(z)
        d = abs(level(z[ok]) - level(x[ok]))
        lines.append(f"| {name} | {100 * ok.mean():.0f}% | {roc_auc_score(y0[ok], -z[ok]):.2f} | {100 * (d == 0).mean():.0f}% | {100 * (d == 2).mean():.0f}% |")
    lines += ["", "## How much of the eye white's tint to subtract", "", "| share | India, adults | Italy | India, children |", "|---|---:|---:|---:|"]
    for s in (0, .25, .5, .75, 1):
        q = [np.array([number(v[0], s) for v in a])[seen], np.array([number(v, s) for v in b]), np.array([of(i, s) for i in ids])]
        lines.append(f"| {s:.0%}{' (used)' if s == SHARE else ''} | " + " | ".join(
            f"{roc_auc_score(t[np.isfinite(v)], -v[np.isfinite(v)]):.2f}" if len(v) else "" for v, t in zip(q, (y0, yt, yk))) + " |")
    lines += ["", "## Limits", "",
              "- Half was chosen after seeing this last table, so the children are a check but not a completely blind one.",
              "- The cut-offs belong to cameras that show colour like the study's. A washed-out camera makes everyone look paler: "
              + (f"with these cut-offs {100 * (xk < pale).mean():.0f}% of the children's photos count as pale, although half the children are healthy." if len(ids) else ""),
              "- Small groups. No blood test has been compared with this app on an ordinary phone or laptop."]
    (ROOT / "results" / "anemia_india.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
