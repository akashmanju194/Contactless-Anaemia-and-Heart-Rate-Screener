"""Train and test the eyelid tracer (tracks/hemoglobin/finder.py).

    python -m eval.eyelid_finder              # -> models/eyelid_finder.npz, results/eyelid_finder.md  (about 4 min)
    python -m eval.eyelid_finder --test-only  # keep the installed weights (about 1 min)

Training: the first 70% of 547 half-face phone photos with hand-drawn eyelids (Rahman et al., CC BY 4.0,
data/conjunctiva_seg) and the Italian Eyes-defy close-ups with expert outlines. Each is shown at several
distances, tilts, lamp colours and camera settings. Faces without a pulled-down lid are "nothing here".
Never trained on, used for testing: the last 25% of the phone photos (photos are in shooting order; the
same person may appear in neighbouring numbers, so the 5% between is left out), all Indian Eyes-defy
photos, and other people's faces for false alarms.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")          # eight workers, one core each

import cv2
import numpy as np

from eval.datasets import eyes_defy
from eval.tune_hr import recordings
from tracks.hemoglobin import finder

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT / "data" / "conjunctiva_seg"
PHOTOS, OUT = 547, ROOT / "results" / "eyelid_finder.md"


# ------------------------------------------------------------ pictures
def phone_photo(n: int, side: int = 1280):
    img = cv2.imread(str(SEG / "Images" / f"{n}.png"), cv2.IMREAD_REDUCED_COLOR_2)
    m = cv2.imread(str(SEG / "Masks Annotator 1" / f"{n}.png"))
    if img is None or m is None:
        return None
    f = side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img, cv2.resize((m.max(2) > 0).astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def study_photo(photo: str, outline: str, side: int = 1280):
    """An Eyes-defy photo with the expert outline of the whole inner eyelid (palpebral + forniceal)."""
    img, cut = cv2.imread(photo, cv2.IMREAD_REDUCED_COLOR_2), eyes_defy.read_cutout(Path(outline))
    if img is None or cut is None:
        return None
    f = side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img, cv2.resize(eyes_defy.cutout_mask(cut).astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def study_files(country: str):
    kw = dict(held_out_ok=True, purpose="test of the eyelid outline") if country == "india" else {}
    return [(str(r.photo), str(r.palpebral.with_name(r.palpebral.name.replace("_palpebral", "_forniceal_palpebral"))))
            for r in eyes_defy.load(country, **kw)[0]]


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


# ------------------------------------------------------------ variations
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


def closer(img, mask, share, rng, tilt=25):
    """Crop so that the eyelid fills `share` of the width, off-centre and tilted."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    w = (xs.max() - xs.min()) / share
    cx = (xs.min() + xs.max()) / 2 + rng.uniform(-.5, .5) * (1 - share) * w
    cy = (ys.min() + ys.max()) / 2 + rng.uniform(-.2, .2) * .75 * w
    M = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-tilt, tilt), 320 / w)
    M[:, 2] += (160 - cx, 120 - cy)
    return (cv2.warpAffine(img, M, (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT),
            cv2.warpAffine(mask, M, (320, 240), flags=cv2.INTER_NEAREST))


def relight(img, rng):
    """Another lamp, exposure, camera contrast, colour strength, focus and noise."""
    x = np.clip((img / 255.) ** 2.2 * np.exp(rng.normal(0, [.35, .1, .2]) + rng.normal(0, .35)), 0, 1) ** (1 / 2.2 * rng.uniform(.75, 1.3))
    grey = x.mean(2, keepdims=True)
    x = np.clip(grey + (x - grey) * rng.uniform(.7, 1.4), 0, 1) * 255
    if rng.random() < .4:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.6, 2.5))
    return np.clip(x + rng.normal(0, rng.uniform(0, 6), x.shape), 0, 255).astype(np.uint8)


# ------------------------------------------------------------ training
def pick(small, mask, rng, n=130):
    """Pixels to learn from: eyelid, anywhere else, right beside the eyelid, and the reddest non-eyelid (lips, nails)."""
    m8 = mask.astype(np.uint8)
    near = cv2.dilate(m8, np.ones((3, 3), np.uint8)).astype(bool)                  # the edge itself is ambiguous
    beside = np.flatnonzero(cv2.dilate(m8, np.ones((31, 31), np.uint8)).astype(bool) & ~near)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
    red, neg, pos = (lab[..., 1] - lab[..., 2] / 2).ravel(), np.flatnonzero(~near), np.flatnonzero(mask)
    hard = neg[np.argsort(-red[neg])[:max(1, len(neg) // 12)]]
    idx = [rng.choice(neg, n), rng.choice(hard, n // 2)]
    idx += [rng.choice(v, min(k, len(v)), replace=False) for v, k in ((pos, n + 20), (beside, n)) if len(v)]
    idx = np.concatenate(idx)
    ys, xs = np.unravel_index(idx, mask.shape)
    return finder.pixel_features(small, ys, xs), mask.ravel()[idx].astype(int)


def samples(job):
    cv2.setNumThreads(1)
    seed, source = job
    rng = np.random.default_rng(seed)
    if isinstance(source, str):
        rows = []
        for f in faces(source):
            s, _ = finder.small_copy(relight(f, rng))
            rows.append(pick(s, np.zeros(s.shape[:2], bool), rng))
    else:
        got, rows = phone_photo(source) if isinstance(source, int) else study_photo(*source), []
        for k in range(6 if got else 0):
            v = further(*got, float(rng.choice([1, .75, .5, .35]))) if isinstance(source, int) and k < 2 else closer(*got, rng.uniform(.3, .98), rng)
            if v is None:
                continue
            img, m = (a[:, ::-1] for a in v) if rng.random() < .5 else v
            s, _ = finder.small_copy(relight(img, rng))
            rows.append(pick(s, cv2.resize(np.ascontiguousarray(m), s.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0, rng))
    return tuple(np.concatenate(v) for v in zip(*rows)) if rows else None


def train(ex, face_recordings) -> None:
    from sklearn.neural_network import MLPClassifier
    sources = [*range(1, round(.7 * PHOTOS) + 1), *study_files("italy"), *face_recordings]
    X, y = (np.concatenate(v) for v in zip(*(p for p in ex.map(samples, enumerate(sources), chunksize=4) if p)))
    mean, scale = X.mean(0), X.std(0) + 1e-6
    print(f"{len(y)} pixels, {y.mean():.0%} eyelid", flush=True)
    net = MLPClassifier((64, 32), batch_size=2048, learning_rate_init=2e-3, max_iter=16, random_state=0).fit((X - mean) / scale, y)
    finder.MODEL_PATH.parent.mkdir(exist_ok=True)
    np.savez(finder.MODEL_PATH, mean=mean, scale=scale, **{f"w{i}": w.astype(np.float32) for i, w in enumerate(net.coefs_)},
             **{f"b{i}": b.astype(np.float32) for i, b in enumerate(net.intercepts_)})


# ------------------------------------------------------------ testing
VIEWS = ("half a face, as photographed", "further away (half size)", "far (one third)", "close-up (eyelid across 90% of the picture)")


def overlap(img, truth) -> float:
    """Dice: 1 = the same area as the hand-drawn outline, 0 = no overlap."""
    t = finder.trace(img)
    if t is None:
        return 0.0
    x0, y0, x1, y1 = finder.frame_around(img.shape, t.box)
    mine = np.zeros(img.shape[:2], np.uint8)
    if t.mask.shape != (y1 - y0, x1 - x0):                                     # the last zoom moved the frame slightly
        x0, y0 = locate(img, t.crop)
        y1, x1 = y0 + t.mask.shape[0], x0 + t.mask.shape[1]
    mine[y0:y1, x0:x1] = t.mask
    return float(2 * (mine & truth).sum() / max(1, mine.sum() + truth.sum()))


def locate(img, crop):
    """Where a crop (a view into img) starts."""
    off = crop.__array_interface__["data"][0] - img.__array_interface__["data"][0]
    return (off % img.strides[0]) // img.strides[1], off // img.strides[0]


def test(source):
    cv2.setNumThreads(1)
    got = phone_photo(source) if isinstance(source, int) else study_photo(*source)
    if got is None:
        return None
    if not isinstance(source, int):
        return [overlap(np.ascontiguousarray(got[0]), got[1])]
    views = [further(*got, s) for s in (1, .5, .33)] + [closer(*got, .9, np.random.default_rng(source))]
    return [overlap(np.ascontiguousarray(i), m) for i, m in views]


def seen_nothing(rec: str):
    return [finder.trace(f, thorough=False) is not None for f in faces(rec)]


def main() -> None:
    mcd = lambda stage: [r for d, r in recordings(stage) if d == "mcd_rppg"]
    if "--test-only" not in sys.argv:
        with ProcessPoolExecutor(8) as ex:
            train(ex, mcd("tune"))
    with ProcessPoolExecutor(8) as ex:                                     # new workers, so they load the new weights
        phone = np.array([r for r in ex.map(test, range(round(.75 * PHOTOS), PHOTOS + 1), chunksize=4) if r])
        india = np.array([r for r in ex.map(test, study_files("india"), chunksize=4) if r])
        alarms = np.concatenate(list(ex.map(seen_nothing, mcd("test"))))
    lines = ["# Finding and tracing the inner eyelid", "",
             "Overlap (Dice) with an outline drawn by hand: 1 is identical, 0 is none. Two people outlining the same phone photos "
             "agree at about 0.73. **Found** means an overlap of at least 0.5. None of these photos were used for training.", "",
             "| photos | number | found | typical overlap | worst tenth, at most |", "|---|---:|---:|---:|---:|"]
    for name, v in [*((f"phone, {n}", phone[:, i]) for i, n in enumerate(VIEWS)), ("India study, close-ups with a lamp", india[:, 0])]:
        lines.append(f"| {name} | {len(v)} | {100 * (v >= .5).mean():.0f}% | {np.median(v):.2f} | {np.percentile(v, 10):.2f} |")
    lines += ["", f"False alarms on {len(alarms)} ordinary face pictures with no eyelid pulled down: {100 * alarms.mean():.0f}%. "
              "The live camera also needs several matching frames in a row, and the outline is shown with the answer.", "",
              "The phone photos come from one collection, and the same person may be in the training and the test part."]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
