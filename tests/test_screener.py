"""Checks for the screening app's logic (no camera, no dataset, no trained model needed).

    python -m tests.test_screener
"""

from __future__ import annotations

import numpy as np

from app.screener import EyelidOutcome, advice, check_eyelid, check_photo_file, hr_text, result_screen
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
