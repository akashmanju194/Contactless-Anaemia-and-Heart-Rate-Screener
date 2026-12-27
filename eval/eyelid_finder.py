"""Train and test the eyelid finder (tracks/hemoglobin/finder.py).

    python -m eval.eyelid_finder              # -> models/eyelid_finder.npz, results/eyelid_finder.md
    python -m eval.eyelid_finder --test-only  # keep the installed weights

Data: 547 half-face phone photos with hand-drawn inner-eyelid masks (Rahman et al., CC BY 4.0,
data/conjunctiva_seg). Photos are in shooting order and the same person may appear in neighbouring
numbers, so the split is by position, not at random: the first 70% train, the last 25% test, and the
5% between them is unused. Faces without a pulled-down eyelid (MCD tune patients) are extra
"nothing here" examples; MCD test patients count the false alarms.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier

from eval.tune_hr import recordings
from tracks.hemoglobin import eyelid, finder

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT / "data" / "conjunctiva_seg"
SCALES = {"close (eyelid as photographed)": 1.0, "further away (half size)": 0.5, "far (one third)": 0.33}


def photo(n: int, side: int = 1280):
    img = cv2.imread(str(SEG / "Images" / f"{n}.png"), cv2.IMREAD_REDUCED_COLOR_2)
    m = cv2.imread(str(SEG / "Masks Annotator 1" / f"{n}.png"))
    if img is None or m is None:
        return None
    f = side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img, cv2.resize((m.max(2) > 0).astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def further(img, mask, scale):
    """The same photo as a smaller part of the frame, on a blurred copy of itself."""
    if scale == 1:
        return img, mask
    h, w = img.shape[:2]
    tiny = cv2.GaussianBlur(cv2.resize(img, (max(8, w // 16), max(8, h // 16)), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    out, m = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC), np.zeros_like(mask)
    s, ms = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    y, x = (h - s.shape[0]) // 2, (w - s.shape[1]) // 2
    out[y:y + s.shape[0], x:x + s.shape[1]], m[y:y + s.shape[0], x:x + s.shape[1]] = s, ms
    return out, m


def samples(n: int):
    cv2.setNumThreads(1)
    got = photo(n, 640)
    if got is None:
        return None
    rng, X, y = np.random.default_rng(n), [], []
    for _ in range(4):
        img, m = further(*got, float(rng.choice([1, 1, .75, .5, .35])))
        if rng.random() < .5:
            img, m = img[:, ::-1], m[:, ::-1]
        img = np.clip(255 * (np.clip(img * rng.uniform(.75, 1.25) * rng.uniform(.85, 1.15, 3), 0, 255) / 255) ** rng.uniform(.75, 1.3), 0, 255)
        if rng.random() < .5:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 3))
        s, f = finder.small_copy(np.ascontiguousarray(np.clip(img + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)))
        ms = cv2.resize(np.ascontiguousarray(m), s.shape[1::-1], interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_NEAREST)
        X_, y_ = pick(s, ms > 0, rng)
        X.append(X_)
        y.append(y_)
    return np.concatenate(X), np.concatenate(y)


def pick(s, mask, rng, n_pos=150, n_neg=350):
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)       # the edge itself is ambiguous
    red = eyelid.red_index(s)[1]
    pos, neg = np.flatnonzero(mask), np.flatnonzero(~near)
    hard = neg[np.argsort(-red.ravel()[neg])[:max(1, len(neg) // 12)]]                     # lips, nails, sore skin
    idx = np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False) if len(pos) else pos,
                          rng.choice(neg, n_neg // 2), rng.choice(hard, n_neg // 2)]).astype(int)
    ys, xs = np.unravel_index(idx, mask.shape)
    return finder.pixel_features(s, ys, xs), mask.ravel()[idx].astype(int)


def faces(rec_id: str, every: int = 900):
    from eval.datasets.mcd import MCD
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(MCD().load(rec_id).video_path))
    out = []
    for k in range(5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 30 + k * every)
        ok, f = cap.read()
        if ok:
            h, w = f.shape[:2]
            out += [f, f[h // 5:-h // 5, w // 4:-w // 4].copy()]          # as recorded, and as if closer
    return out


def hit(box, mask) -> bool:
    """The box is on the eyelid: centre inside the mask's box (20% margin) and a similar width."""
    ys, xs = np.nonzero(mask)
    if box is None or not len(xs):
        return False
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my, w = .2 * (x1 - x0), .2 * (y1 - y0) + 4, x1 - x0
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return x0 - mx <= cx <= x1 + mx and y0 - my <= cy <= y1 + my and .4 * w <= box[2] <= 2.5 * w


def test(n: int):
    cv2.setNumThreads(1)
    got = photo(n)
    if got is None:
        return None
    row = {}
    for name, s in SCALES.items():
        img, m = further(*got, s)
        old, new = eyelid.locate_eyelid(img), finder.find(img)
        row[name] = (hit(old, m), old is not None, hit(new and new[0], m), new is not None)
    return row


def train_finder(train, blank_recordings) -> None:
    with ProcessPoolExecutor(6) as ex:
        parts = [p for p in ex.map(samples, train, chunksize=8) if p]
        blank = [f for fs in ex.map(faces, blank_recordings) for f in fs]
        rng = np.random.default_rng(0)
        for f in blank:
            s, _ = finder.small_copy(f)
            parts.append(pick(s, np.zeros(s.shape[:2], bool), rng, n_neg=400))
        X, y = (np.concatenate(v) for v in zip(*parts))
        mean, scale = X.mean(0), X.std(0) + 1e-6
        print(f"{len(parts)} image groups, {len(y)} pixels, {y.mean():.2f} eyelid", flush=True)
        net = MLPClassifier((48, 24), batch_size=1024, learning_rate_init=2e-3, max_iter=14, alpha=1e-4, random_state=0)
        net.fit((X - mean) / scale, y)
        finder.MODEL_PATH.parent.mkdir(exist_ok=True)
        np.savez(finder.MODEL_PATH, mean=mean, scale=scale, **{f"w{i}": w.astype(np.float32) for i, w in enumerate(net.coefs_)},
                 **{f"b{i}": b.astype(np.float32) for i, b in enumerate(net.intercepts_)})


def main() -> None:
    n = 547
    train, held = range(1, round(.7 * n) + 1), range(round(.75 * n), n + 1)
    mcd = lambda stage: [r for d, r in recordings(stage) if d == "mcd_rppg"]
    if "--test-only" not in sys.argv:
        train_finder(train, mcd("tune"))
    with ProcessPoolExecutor(6) as ex:                                     # new workers, so they load the new weights
        rows = [r for r in ex.map(test, held, chunksize=4) if r]
        plain = [f for fs in ex.map(faces, mcd("test")) for f in fs]
        false_new = np.mean([v is not None for v in ex.map(finder.find, plain, chunksize=8)])
        false_old = np.mean([v is not None for v in ex.map(eyelid.locate_eyelid, plain, chunksize=8)])
    lines = ["# Finding the inner eyelid in half-face photos", "",
             f"{len(rows)} test photos (phone, half a face, eyelid pulled down by hand), taken after the {len(train)} training photos. "
             "**Found** = the box is centred on the hand-drawn eyelid and of similar width. The same person may appear in both parts; "
             "the dataset does not say who is who.", "",
             "| view | old colour rule: found | learned finder: found | learned finder: box in the wrong place |", "|---|---:|---:|---:|"]
    for name in SCALES:
        v = np.array([r[name] for r in rows], float)
        lines.append(f"| {name} | {100 * v[:, 0].mean():.0f}% | {100 * v[:, 2].mean():.0f}% | {100 * (v[:, 3] - v[:, 2]).mean():.0f}% |")
    lines += ["", f"False alarms on {len(plain)} ordinary face pictures with no eyelid pulled down (MCD test patients): "
              f"old rule {100 * false_old:.0f}%, learned finder {100 * false_new:.0f}%. The app also checks sharpness, brightness and redness "
              "before using a box, and the person confirms the outline."]
    (ROOT / "results" / "eyelid_finder.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
