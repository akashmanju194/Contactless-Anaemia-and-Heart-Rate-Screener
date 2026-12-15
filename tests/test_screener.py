"""Checks for the screening app's logic (no camera, no dataset, no trained model needed).

    python -m tests.test_screener
"""

from __future__ import annotations

import numpy as np

from app.screener import BoxDrawer, EyelidOutcome, advice, check_eyelid, check_photo_file, hr_text, result_screen
from tracks.heart_rate.measurement import combine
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


def test_hr_unreliable_says_retry():
    good = combine([72, 73, 72, 71, 72, 73] * 3, [True] * 18)
    assert hr_text(good) == ("72 BPM", True)
    few = combine([72, 140, 60], [True, False, False])
    assert hr_text(few) == ("Please retry", False)
    low = combine([60, 90, 120, 75, 100, 65, 110, 80, 95, 70], [True] * 4 + [False] * 6)  # low confidence
    assert low.confidence == "low" and hr_text(low)[0] == "Please retry"


def test_eyelid_quality_checks():
    m = dummy_model()
    ok = check_eyelid(eye_like(), m)
    print(f"  clear photo -> ok={ok.ok} {ok.reason}")
    assert ok.ok and ok.probability is not None
    for name, crops, expect in (("dark", eye_like(gain=0.2), "too dark"), ("blurry", eye_like(blur=True), "blurry")):
        out = check_eyelid(crops, m)
        print(f"  {name} photo -> {out.reason}")
        assert not out.ok and out.reason == expect


def test_photo_file():
    """Eyelid check from a photo file (as from a phone); unreadable files get a clear message."""
    import tempfile
    from pathlib import Path

    import cv2
    m = dummy_model()
    with tempfile.TemporaryDirectory() as d:
        good, bad = Path(d) / "eye.jpg", Path(d) / "eye.heic"
        cv2.imwrite(str(good), eye_like()[0])            # the test makes its own fake photo
        bad.write_bytes(b"not an image")
        out = check_photo_file(str(good), m)
        print(f"  photo file -> ok={out.ok}")
        assert out.ok and out.probability is not None
        out = check_photo_file(str(bad), m)
        print(f"  unreadable file -> {out.reason}")
        assert not out.ok and "could not read" in out.reason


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


def test_box_drawer():
    import cv2
    d = BoxDrawer()
    d.on_mouse(cv2.EVENT_LBUTTONDOWN, 200, 150)
    d.on_mouse(cv2.EVENT_MOUSEMOVE, 120, 90)
    assert d.take() is None                                              # still dragging
    d.on_mouse(cv2.EVENT_LBUTTONUP, 100, 80)
    assert d.take() == (100, 80, 100, 70) and d.take() is None


def test_box_trusts_the_user():
    """A pale, shadowed eyelid is refused automatically but used when the user boxes it."""
    import cv2

    from tracks.hemoglobin import eyelid
    img = np.full((750, 1000, 3), (75, 100, 130), np.float32)                    # shadowed skin (BGR)
    cv2.ellipse(img, (480, 330), (110, 75), 0, 0, 360, (92, 98, 150), -1)        # pale inner eyelid
    cv2.ellipse(img, (480, 305), (108, 62), 0, 0, 360, (150, 175, 180), -1)      # eye white
    img = np.clip(img + np.random.default_rng(2).normal(0, 8, img.shape), 0, 255).astype(np.uint8)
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


def test_unreliable_light_gives_no_score():
    """Tinted or overexposed photos -> "retake", never a blood-test or "Looks fine" answer."""
    m, good = light_model(), eye_like()[0].astype(np.float32)
    good[60:170] += (12, -3, 0)                                           # slightly bluish eye white, as in training
    cases = {"": (1, 1, 1), "light too yellow": (0.75, 1, 1), "light too green": (0.95, 1.08, 0.95),
             "too bright + light too yellow": (1, 1, 1.3)}
    for expect, gain in cases.items():
        out = check_eyelid([np.clip(good * gain, 0, 255).astype(np.uint8)], m)
        print(f"  BGR gain {gain} -> {out.light or 'light ok'}: {advice(out)[0]}")
        assert out.ok and out.light == expect
        assert (out.probability is None) == bool(expect) and ("retake" in advice(out)[0]) == bool(expect)
        result_screen(None, out, 0.5)


def test_advice_and_result_screen():
    assert advice(EyelidOutcome(True, "", 0.8, True))[0] == "Please get a blood test"
    assert advice(EyelidOutcome(True, "", 0.1, False))[0] == "Looks fine"
    assert "retake" in advice(None)[0]
    img = result_screen(combine([72] * 18, [True] * 18), EyelidOutcome(True, "", 0.8, True), 0.33)
    assert img.shape == (520, 860, 3)


def test_no_photo_is_saved():
    """The app must never write images: no imwrite / VideoWriter / np.save in the app or eyelid code."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in ("app/screener.py", "tracks/hemoglobin/eyelid.py", "tracks/hemoglobin/model.py"):
        src = (root / f).read_text()
        for bad in ("imwrite", "VideoWriter", "np.save", "savez"):
            assert bad not in src, f"{f} contains {bad}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all passed")
