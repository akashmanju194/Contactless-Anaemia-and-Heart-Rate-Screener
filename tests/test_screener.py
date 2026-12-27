"""Checks for the screening app's logic (no camera, no dataset, no trained model needed).

    python -m tests.test_screener
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from app.checks import check_picture, judge_looks, lamp_test
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import FEATURES, AnemiaModel


def dummy_model(threshold=0.5):
    k = len(FEATURES)
    return AnemiaModel(np.zeros(k), np.ones(k), np.zeros(k), 0.0, threshold, {})   # always p = 0.5


def eye_like(seed=0, gain=1.0, blur=False):
    """A fake close-up: skin, a white band (eye white) and a red band (inner eyelid), with texture."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((360, 512, 3), np.float32)
    img[:] = (90, 110, 150)                               # skin (BGR)
    img[60:170] = (225, 225, 230)                         # eye white
    img[170:260, 40:470] = (95, 90, 215)                  # red inner eyelid
    img += rng.normal(0, 12, img.shape)                   # texture / vessels / noise
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), 6)
    return [np.clip(img * gain, 0, 255).astype(np.uint8)] * 3


def test_eyelid_quality_checks():
    m = dummy_model()
    ok = check_picture(eye_like()[0], m)
    assert ok.ok and ok.flagged is True and ok.route == "direct"
    assert ok.outline().shape[2] == 3 and len(lamp_test(ok, m)) == 4
    for img, expect in ((eye_like(gain=0.2)[0], "too dark"), (eye_like(blur=True)[0], "blurry"), (None, "unreadable"),
                        (np.zeros((20, 20, 3), np.uint8), "too small")):
        out = check_picture(img, m)
        print(f"  -> {out.reason}")
        assert not out.ok and out.reason == expect


def test_photo_from_memory():
    import cv2
    data = cv2.imencode(".jpg", eye_like()[0])[1].tobytes()
    assert eyelid.decode_photo(data).shape == (360, 512, 3)
    assert eyelid.decode_photo(b"not an image") is None and eyelid.decode_photo(b"") is None


def test_frames_that_disagree_give_no_answer():
    """Webcam: several frames of one eyelid. A split vote is reported as such, not hidden."""
    m, looks = dummy_model(), [eyelid.analyse(eye_like(seed=i)[0]) for i in range(4)]
    with patch.object(m, "probability", side_effect=[.9, .8, .2, .1]):
        split = judge_looks(looks, m)
    assert split.ok and split.flagged is None and split.problem == "frames disagree"
    with patch.object(m, "probability", side_effect=[.9, .8, .7, .1]):
        assert judge_looks(looks, m).flagged is True


def test_sclera_features():
    """The fake eye has an eye white above the red eyelid: the sclera features must be found."""
    from tracks.hemoglobin import eyelid
    from tracks.hemoglobin.model import features
    r = eyelid.analyse(eye_like()[0])
    x = features(r.image, r.mask)
    assert x is not None and len(x) == len(FEATURES) and not np.isnan(x).any(), x
    assert x[FEATURES.index("a_minus_sclera")] > 10          # eyelid much redder than the eye white


def warm_half_face():
    """A fake 4000 px phone photo: warm-lit skin everywhere, a small eye with a pulled-down lid, a pink nail."""
    import cv2
    rng = np.random.default_rng(1)
    img = np.zeros((750, 1000, 3), np.float32)
    img[:] = (95, 145, 215)                                                     # warm skin (BGR)
    img[:, 850:] = (110, 160, 185)                                              # wall
    cv2.ellipse(img, (480, 330), (110, 75), 0, 0, 360, (45, 60, 225), -1)       # red inner eyelid...
    cv2.ellipse(img, (480, 305), (108, 62), 0, 0, 360, (160, 215, 232), -1)     # ...below the eye white
    cv2.circle(img, (480, 285), 42, (25, 35, 45), -1)                           # iris
    cv2.ellipse(img, (620, 520), (45, 30), 0, 0, 360, (160, 180, 240), -1)      # finger nail
    img += rng.normal(0, 10, img.shape)
    return cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def test_wide_warm_photo():
    """Half a face in warm light: the eyelid is located by itself, and also inside a hand-drawn box."""
    from tracks.hemoglobin import eyelid
    img = warm_half_face()
    x, y, w, h = eyelid.locate_eyelid(img)
    print(f"  located x={x} y={y} w={w} h={h}")
    assert 1400 < x + w / 2 < 2440 and 1200 < y + h / 2 < 1700          # true lid: around (1920, 1540)
    for box in (None, (1480, 1400, 900, 260)):
        r = eyelid.analyse(img, box=box)
        b, g, red = r.image[r.mask].mean(axis=0)
        print(f"  box={box} -> ok={r.ok} {r.reason} region {r.region_frac:.2f}, mean R/G {red / g:.1f}")
        assert r.ok and red / g > 2.5                                    # eyelid (3.8), not skin (1.5)
    plain = img.copy()
    plain[1000:1700, 1400:2440] = img[2200:2900, 400:1440]               # cover the eye with skin
    assert not eyelid.analyse(plain).ok


def test_box_trusts_the_user():
    """A pale, shadowed eyelid is refused automatically but used when the user boxes it."""
    import cv2

    from tracks.hemoglobin import eyelid
    img = np.full((750, 1000, 3), (75, 100, 130), np.float32)                    # shadowed skin (BGR)
    cv2.ellipse(img, (480, 330), (110, 75), 0, 0, 360, (92, 98, 150), -1)        # pale inner eyelid
    cv2.ellipse(img, (480, 305), (108, 62), 0, 0, 360, (150, 175, 180), -1)      # eye white
    img = np.clip(img + np.random.default_rng(2).normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    with patch("tracks.hemoglobin.finder.find", return_value=None):              # the learned finder may well see it
        assert not eyelid.analyse(img).ok
    r = eyelid.analyse(img, box=(370, 350, 220, 60))
    b, g, red = r.image[r.mask].mean(axis=0)
    print(f"  boxed pale lid -> ok={r.ok} {r.reason}, mean R/G {red / g:.2f} (lid 1.53, skin 1.30)")
    assert r.ok and red / g > 1.42
    assert eyelid.analyse((img * 0.3).astype(np.uint8), box=(370, 350, 220, 60)).reason == "too dark"


def light_model():
    """Dummy model whose light limits are the real training ones (feature ranges left wide open)."""
    m = dummy_model()
    m.lo, m.hi = np.full(len(FEATURES), -1000.0), np.full(len(FEATURES), 1000.0)
    m.white = np.array([[0.8, 17.6], [-15.5, 3.7]])
    return m


def corrected_model():
    from tracks.hemoglobin.model import CorrectedModel
    return CorrectedModel(np.array([.73, .58, .58]), np.zeros(7), np.ones(7), np.zeros(7), 0.0, 0.5, {})


def test_unusual_light():
    """Tinted photo: corrected with the eye white if that model is there, otherwise no answer.
    Overexposed eyelid: never an answer, its colour is gone."""
    m, good = light_model(), eye_like()[0].astype(np.float32)
    good[60:170] += (12, -3, 0)                                           # slightly bluish eye white, as in training
    tinted = np.clip(good * (0.75, 1, 1), 0, 255).astype(np.uint8)
    burnt = np.clip(good * (1, 1, 1.3), 0, 255).astype(np.uint8)
    assert check_picture(good.astype(np.uint8), m).route == "direct"
    refused = check_picture(tinted, m)
    assert refused.ok and refused.flagged is None and refused.problem == "light too yellow"
    m.corrected = corrected_model()
    fixed = check_picture(tinted, m)
    assert fixed.route == "corrected" and fixed.flagged is not None
    assert check_picture(burnt, m).flagged is None


def test_correction_undoes_a_lamp():
    """The same eyelid under two lamps gives nearly the same features once corrected."""
    from tracks.hemoglobin.features import from_linear, to_linear
    c, r = corrected_model(), eyelid.analyse(eye_like()[0])
    lamp = from_linear(to_linear(r.image) * np.array([.6, .95, 1.0]))
    a, b = c.features(r.image, r.mask), c.features(lamp, r.mask)
    assert abs(a - b)[2:].max() < 2.5 and abs(a - b)[:2].max() < 0.15, (a, b)


def test_no_photo_is_saved():
    """The app must never write images: no imwrite / VideoWriter / np.save in the app or eyelid code."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in ("app/engine.py", "app/server.py", "app/camera.py", "app/checks.py", "tracks/hemoglobin/eyelid.py", "tracks/hemoglobin/finder.py"):
        src = (root / f).read_text()
        for bad in ("imwrite", "VideoWriter", "np.save", "savez", "write_bytes", "write_text"):
            assert bad not in src, f"{f} contains {bad}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all passed")
