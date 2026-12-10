"""Reader for *uncompressed* AVI files (raw DIB frames), using only NumPy.

Why: UBFC-rPPG stores its videos as uncompressed 24-bit AVI in the OpenDML
(>1 GB) layout. The FFmpeg bundled with opencv-python 5.1 crashes the whole
process (bus error) when opening these files. The format is simple enough
to read directly:

    RIFF 'AVI '                      first part
      LIST 'hdrl' ... strf           frame size, bit depth, compression (0 = none)
      LIST 'movi'
        '00db' <width*height*3 bytes> one chunk per frame, rows bottom-up, BGR
        ...
    RIFF 'AVIX'                      later parts (OpenDML), more 'movi' lists
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator

import numpy as np


class RawAviError(ValueError):
    pass


def _iter_chunks(f, start: int, end: int):
    """Yield (fourcc, list_type or None, data_offset, size) for chunks in [start, end)."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        header = f.read(8)
        if len(header) < 8:
            return
        fourcc, size = header[:4], struct.unpack("<I", header[4:])[0]
        list_type = None
        data = pos + 8
        if fourcc in (b"RIFF", b"LIST"):
            list_type = f.read(4)
        yield fourcc, list_type, data, size
        pos = data + size + (size & 1)  # chunks are padded to even length


def read_header(path: str | Path) -> dict:
    """Width, height, bit depth and compression from the first stream's 'strf'."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        file_end = f.tell()
        for fourcc, ltype, data, size in _iter_chunks(f, 0, file_end):
            if fourcc != b"RIFF" or ltype != b"AVI ":
                raise RawAviError(f"{path}: not an AVI file")
            for c, lt, d, s in _iter_chunks(f, data + 4, data + size):
                if c == b"LIST" and lt == b"hdrl":
                    for c2, lt2, d2, s2 in _iter_chunks(f, d + 4, d + s):
                        if c2 == b"LIST" and lt2 == b"strl":
                            for c3, _, d3, s3 in _iter_chunks(f, d2 + 4, d2 + s2):
                                if c3 == b"strf":
                                    f.seek(d3)
                                    (_, w, h, _, bits, comp) = struct.unpack("<IiiHHI", f.read(20))
                                    return dict(width=w, height=abs(h), bottom_up=h > 0,
                                                bits=bits, compression=comp)
            break
    raise RawAviError(f"{path}: no stream format found")


def is_uncompressed_avi(path: str | Path) -> bool:
    try:
        h = read_header(path)
    except (RawAviError, OSError, struct.error):
        return False
    return h["compression"] == 0 and h["bits"] == 24


def frame_offsets(path: str | Path) -> list[int]:
    """File offsets of every video frame chunk ('00db'/'00dc'), in order."""
    offsets = []
    with open(path, "rb") as f:
        f.seek(0, 2)
        file_end = f.tell()
        for fourcc, ltype, data, size in _iter_chunks(f, 0, file_end):
            if fourcc != b"RIFF" or ltype not in (b"AVI ", b"AVIX"):
                continue
            for c, lt, d, s in _iter_chunks(f, data + 4, min(data + size, file_end)):
                if c == b"LIST" and lt == b"movi":
                    for c2, _, d2, s2 in _iter_chunks(f, d + 4, min(d + s, file_end)):
                        if c2[2:] in (b"db", b"dc") and s2 > 0:
                            offsets.append(d2)
    return offsets


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yield each frame as a (H, W, 3) uint8 BGR array, top row first (like OpenCV)."""
    h = read_header(path)
    if h["compression"] != 0 or h["bits"] != 24:
        raise RawAviError(f"{path}: only uncompressed 24-bit AVI is supported")
    w, hgt = h["width"], h["height"]
    row = (w * 3 + 3) & ~3          # DIB rows are padded to 4 bytes
    nbytes = row * hgt
    with open(path, "rb") as f:
        for off in frame_offsets(path):
            f.seek(off)
            buf = f.read(nbytes)
            if len(buf) < nbytes:
                return
            frame = np.frombuffer(buf, np.uint8).reshape(hgt, row)[:, : w * 3].reshape(hgt, w, 3)
            yield frame[::-1].copy() if h["bottom_up"] else frame.copy()
