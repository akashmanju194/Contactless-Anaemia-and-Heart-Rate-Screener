"""Loader checks on a tiny fake UBFC folder (no real data needed).

    python -m tests.test_datasets
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from eval.datasets import UBFC


def _make_fake_subject(root: Path, name: str, n: int = 12) -> None:
    d = root / name
    d.mkdir(parents=True)
    t = np.arange(n) / 30.0 + 5.0               # deliberately not starting at 0
    hr = np.full(n, 72.0)
    hr[3] = 0.0                                   # an oximeter dropout
    ppg = np.sin(np.arange(n))
    (d / "ground_truth.txt").write_text("\n".join(" ".join(f"{v:.6e}" for v in row) for row in (ppg, hr, t)))
    vw = cv2.VideoWriter(str(d / "vid.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(n):
        vw.write(np.full((48, 64, 3), i * 10, np.uint8))
    vw.release()


def test_ubfc_loader():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_fake_subject(root, "subject10")
        _make_fake_subject(root, "subject2")
        (root / "subject5").mkdir()               # incomplete: must be skipped
        ds = UBFC(root)
        assert ds.subject_ids() == ["subject2", "subject10"]   # numeric order
        rec = ds.load("subject2")
        assert rec.gt_time[0] == 0.0 and np.isnan(rec.gt_hr[3])
        frames = list(rec.frames())
        assert len(frames) == 12
        assert abs(frames[5][0] - 5 / 30) < 1e-5   # frame times come from the ground truth
        assert abs(rec.reference_hr(0, 1) - 72.0) < 1e-9  # dropout ignored
        print(f"  {len(frames)} frames, reference HR {rec.reference_hr(0, 1):.1f}")


def _write_raw_avi(path: Path, frames: list[np.ndarray]) -> None:
    """Minimal uncompressed AVI: bottom-up BGR DIB frames in a 'movi' list."""
    import struct
    h, w, _ = frames[0].shape
    row = (w * 3 + 3) & ~3
    strf = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, row * h, 0, 0, 0, 0)
    chunk = lambda cc, data: cc + struct.pack("<I", len(data)) + data + (b"\0" if len(data) & 1 else b"")
    lst = lambda typ, data: chunk(b"LIST", typ + data)
    hdrl = lst(b"hdrl", chunk(b"avih", bytes(56)) + lst(b"strl", chunk(b"strh", bytes(56)) + chunk(b"strf", strf)))
    movi = b""
    for f in frames:
        rows = np.zeros((h, row), np.uint8)
        rows[:, : w * 3] = f[::-1].reshape(h, w * 3)
        movi += chunk(b"00db", rows.tobytes())
    path.write_bytes(chunk(b"RIFF", b"AVI " + hdrl + lst(b"movi", movi)))


def test_raw_avi_reader():
    from eval.datasets.raw_avi import is_uncompressed_avi, iter_frames
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (6, 5, 3), dtype=np.uint8) for _ in range(4)]  # odd width: row padding
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "raw.avi"
        _write_raw_avi(path, frames)
        assert is_uncompressed_avi(path)
        out = list(iter_frames(path))
        assert len(out) == 4 and all(np.array_equal(a, b) for a, b in zip(out, frames))
        print(f"  {len(out)} frames read back exactly (orientation, BGR order, row padding)")


def test_ppg_reference_hr():
    """Beat detection on a synthetic 30 Hz PPG at 72 BPM with jittered sample times."""
    from eval.datasets.ppg_hr import hr_in_window, ppg_peak_times
    rng = np.random.default_rng(1)
    t = np.arange(0, 60, 1 / 30) + rng.normal(0, 0.002, 1800)
    ppg = np.sin(2 * np.pi * 1.2 * t) + 0.4 * np.sin(4 * np.pi * 1.2 * t + 1) + rng.normal(0, 0.1, len(t))
    peaks = ppg_peak_times(t, ppg)
    hr = hr_in_window(peaks, 20, 30)
    assert abs(hr - 72) < 1, hr
    assert np.isnan(hr_in_window(peaks, 20, 21))          # too few beats -> no reference
    print(f"  PPG reference HR {hr:.2f} (true 72)")


def test_ghana_original_filter_and_fingerprint():
    from eval.datasets.ghana import fingerprint, is_augmented
    assert not is_augmented("Anemic-034.png") and is_augmented("Anemic-034 (3).png")
    assert is_augmented("Non-Anemic-12 - Copy.png")
    rng = np.random.default_rng(0)
    img = rng.integers(20, 256, (10, 17, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (Path(tmp) / f"{k}.png" for k in "abc")
        cv2.imwrite(str(a), img)
        cv2.imwrite(str(b), cv2.copyMakeBorder(np.rot90(img).copy(), 3, 3, 3, 3, cv2.BORDER_CONSTANT))
        cv2.imwrite(str(c), np.clip(img.astype(int) + 1, 0, 255).astype(np.uint8))
        assert fingerprint(a) == fingerprint(b)             # rotated + black border = same photo
        assert fingerprint(a) != fingerprint(c)


def test_measurement_combine():
    from tracks.heart_rate.measurement import combine
    m = combine([70, 71, 70, 72, 71, 140, 70] * 3, [True] * 21)
    assert m.bpm == 71 and m.confidence == "high"
    assert combine([70, 90, 60, 110], [True, True, False, False]).confidence == "none"
    m = combine([60, 80, 70, 95, 65, 75], [True] * 3 + [False] * 3)
    assert m.confidence == "low" and m.n_passing == 3


def test_who_thresholds():
    from tracks.hemoglobin.who import is_anemic, who_threshold
    assert who_threshold(3, "F") == 11.0 and who_threshold(8, "M") == 11.5 and who_threshold(13, "M") == 12.0
    assert who_threshold(30, "F") == 12.0 and who_threshold(30, "M") == 13.0
    assert is_anemic(12.5, 40, "M") and not is_anemic(12.5, 40, "F")


def test_india_is_held_out():
    """Loading the held-out India split without the explicit flag must fail,
    before any file is read and without writing to the access log."""
    from eval.datasets import eyes_defy
    log_before = eyes_defy.ACCESS_LOG.read_text() if eyes_defy.ACCESS_LOG.exists() else None
    try:
        eyes_defy.load("india", root="/nonexistent")
    except eyes_defy.HeldOutError:
        pass
    else:
        raise AssertionError("India loaded without held_out_ok=True")
    after = eyes_defy.ACCESS_LOG.read_text() if eyes_defy.ACCESS_LOG.exists() else None
    assert after == log_before


if __name__ == "__main__":
    test_who_thresholds()
    test_india_is_held_out()
    test_ubfc_loader()
    test_raw_avi_reader()
    test_ppg_reference_hr()
    test_ghana_original_filter_and_fingerprint()
    test_measurement_combine()
    print("all passed")
