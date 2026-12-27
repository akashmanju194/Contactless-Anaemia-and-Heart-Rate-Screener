"""Checks for the eyelid part (no camera, no dataset, no trained model needed).

    python -m tests.test_screener
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from unittest.mock import patch

import cv2
import numpy as np

from app.checks import check_picture, measure_frames
from tracks.hemoglobin import eyelid, finder
from tracks.hemoglobin.features import from_linear, to_linear
from tracks.hemoglobin.pallor import PallorModel

LID = (40, 170, 430, 90)                                 # where eye_like() puts the red band


def dummy_model():
    return PallorModel(pale=1.0, fine=1.3, white=0.0, info=dict(anemic_fine=10, healthy_pale=30))


def eye_like(seed=0, gain=1.0, lid=(95, 90, 215)):
    """A fake close-up: skin, a white band (eye white) and a red band (inner eyelid), with texture."""
    rng = np.random.default_rng(seed)
    img = np.zeros((360, 512, 3), np.float32)
    img[:] = (90, 110, 150)                               # skin (BGR)
    img[60:170] = (225, 225, 230)                         # eye white
    x, y, w, h = LID
    img[y:y + h, x:x + w] = lid                           # red inner eyelid
    img += rng.normal(0, 12, img.shape)                   # texture / vessels / noise
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def lid_trace(img, thorough=True):
    """What the finder should say about eye_like(), so these checks need no trained weights."""
    x, y, w, h = LID
    m = np.zeros(img.shape[:2], bool)
    m[y:y + h, x:x + w] = True
    return finder.Trace(img, m, LID, 0.95)


@contextmanager
def pretend_finder(found=True):
    with patch.object(finder, "trace", lid_trace if found else lambda *a, **k: None), patch.object(finder, "available", lambda: False):
        yield


def test_picture_checks():
    m = dummy_model()
    with pretend_finder():
        ok = check_picture(eye_like(), m)
        assert ok.ok and ok.redness > 1.3 and ok.outline().shape[2] == 3
        assert check_picture(eye_like(gain=0.08), m).reason == eyelid.TOO_DARK
        assert check_picture(eye_like(gain=3), m).reason == eyelid.TOO_BRIGHT
    with pretend_finder(False):
        assert check_picture(eye_like(), m).reason == eyelid.NOT_FOUND
    assert check_picture(None, m).reason == "unreadable"
    assert check_picture(np.zeros((20, 20, 3), np.uint8), m).reason == "too small"


def test_any_light_gets_an_answer():
    """27 December 2026: six of seven good phone photos were refused as too yellow, too bright or blurry."""
    m, img = dummy_model(), eye_like()
    with pretend_finder():
        for lamp in ((1.3, 1, .8), (.35, .85, 1), (.95, 1.1, .9), (.4, .4, .4)):
            assert check_picture(from_linear(to_linear(img) * np.array(lamp)), m).ok, lamp
        assert check_picture(cv2.GaussianBlur(img, (0, 0), 6), m).ok
        plain, dim = (check_picture(from_linear(to_linear(img) * g), m).redness for g in (1, .5))
    assert abs(plain - dim) < 0.08                        # brightness alone doesn't change the number


def test_paler_eyelid_reads_lower():
    m = dummy_model()
    with pretend_finder():
        numbers = [check_picture(eye_like(lid=lid), m).redness for lid in ((95, 90, 215), (130, 130, 215), (165, 170, 215))]
    assert numbers[0] > numbers[1] > numbers[2]


def test_a_drawn_box_always_gives_an_answer():
    """Marking the eyelid by hand used to run into the same refusals as before."""
    m = dummy_model()
    for img in (eye_like(), eye_like(lid=(120, 125, 165)), cv2.GaussianBlur(eye_like(), (0, 0), 6), from_linear(to_linear(eye_like()) * np.array([.35, .85, 1]))):
        with pretend_finder(False):
            look = check_picture(img, m, box=(60, 160, 380, 110))
        assert look.ok and look.redness is not None


def test_several_pictures():
    m = dummy_model()
    assert [m.answer([v]) for v in (.8, 1.1, 1.5)] == ["pale", "unsure", "fine"]
    assert m.answer([.8, .9, 1.5]) == "unsure" and m.contradict([.8, .9, 1.5])
    assert m.answer([.8, .8, .9, .7, 1.5]) == "pale"
    with pretend_finder():
        looks = [eyelid.analyse(eye_like(seed=i)) for i in range(4)]
    assert measure_frames(looks, m).ok and not measure_frames([], m).ok


def test_photo_from_memory():
    data = cv2.imencode(".jpg", eye_like())[1].tobytes()
    assert eyelid.decode_photo(data).shape == (360, 512, 3)
    assert eyelid.decode_photo(b"not an image") is None and eyelid.decode_photo(b"") is None
    assert eyelid.decode_photo(b"\0\0\0\x18ftypheic" + b"\0" * 50) is None                        # broken HEIC


def test_strong_iphone_reds_are_not_cut_off():
    """The wide-colour conversion used to push strong reds to the maximum, which then looked overexposed."""
    img = np.full((200, 200, 3), 120, np.uint8)
    img[50:150, 50:150] = (60, 70, 245)
    jpg, note = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes(), b"ICC_PROFILE Display P3"
    out = eyelid.decode_photo(jpg[:2] + b"\xff\xfe" + (len(note) + 2).to_bytes(2, "big") + note + jpg[2:])      # as a JPEG comment
    red = out[100, 100].astype(int)
    assert red[2] > 240 and red[1] < 70 and out[10, 10].max() < 119                               # made room, kept the colour


def test_heic_opens_on_a_mac():
    if sys.platform != "darwin":
        return
    from tracks.hemoglobin.heic import to_jpeg
    png = cv2.imencode(".png", eye_like())[1].tobytes()  # the same macOS call reads PNG and HEIC
    assert cv2.imdecode(np.frombuffer(to_jpeg(png), np.uint8), 1).shape == (360, 512, 3)


def test_finder_with_real_weights():
    if not finder.available():
        print("  no weights here, skipped")
        return
    noise = np.random.default_rng(0).integers(90, 110, (480, 640, 3), np.uint8)
    assert finder.trace(noise) is None


def test_no_photo_is_saved():
    """The app must never write images: no imwrite / VideoWriter / np.save in the app or eyelid code."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in ("app/engine.py", "app/server.py", "app/camera.py", "app/checks.py", "tracks/hemoglobin/eyelid.py", "tracks/hemoglobin/finder.py", "tracks/hemoglobin/heic.py"):
        src = (root / f).read_text()
        for bad in ("imwrite", "VideoWriter", "np.save", "savez", "write_bytes", "write_text", "tempfile"):
            assert bad not in src, f"{f} contains {bad}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all passed")
