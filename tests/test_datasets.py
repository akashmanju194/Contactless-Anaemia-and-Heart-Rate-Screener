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


if __name__ == "__main__":
    test_ubfc_loader()
    test_raw_avi_reader()
    print("all passed")
