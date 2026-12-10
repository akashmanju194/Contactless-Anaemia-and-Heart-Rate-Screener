"""Ghana conjunctiva dataset (Mendeley Data nt7r8hv2pz).

"Application of Machine Learning in Detecting Iron Deficiency Anemia Using
Conjunctiva image Dataset from Ghana", Appiahene, Asare & Donkoh,
Mendeley Data v1, 2022, doi:10.17632/nt7r8hv2pz.1, CC BY 4.0.

What the download contains (checked, not assumed):
- 4,262 PNG files in one folder, each a pre-segmented conjunctiva crop on a
  black background.
- Label only from the file name: "Anemic-..." or "Non-Anemic/Non-anemic-...".
  NO haemoglobin values, NO age/sex, NO metadata file.
- Augmented copies: "<name> (N).png" and "<name> - Copy.png" are rotations
  and flips of an original. The dataset page says 710 originals (426 anemic,
  284 non-anemic) were augmented to 4,260, but this download holds only 514
  distinct photos; every other file is a rotation/flip of one of them.

Patient grouping (for cross-validation): file names carry a number, e.g.
"Anemic-034", "Anemic-001FV", "Anemic-Conj-026". We cannot tell for sure
which files come from the same person, so we group conservatively: same
label + same number = same group, whatever the series ("Conj", "FV", ...).
Over-grouping only makes the test harder, never falsely easy.

Hidden duplicates: some "originals" are the same photo under another name
(e.g. Anemic-039 = Anemic-130; Anemic-Conj-N-0012/0013/001R are rotations of
one image). Rotating or flipping a PNG keeps the same set of pixel values, so
we fingerprint each image by its sorted foreground pixel values and keep one file per
fingerprint (7 photos exist only under copy-style names, so names alone are not enough). Otherwise copies of one photo land in both train and test.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "ghana_conjunctiva"


@dataclass
class ConjImage:
    path: Path
    anemic: int        # 1 = anemic, 0 = non-anemic
    group: str         # patient group for cross-validation
    original: bool


def _label(name: str) -> int:
    return 0 if name.lower().startswith("non") else 1


def _number(name: str) -> str:
    m = re.findall(r"\d+", name.split("(")[0])
    return str(int(m[-1])) if m else name


def is_augmented(name: str) -> bool:
    return "(" in name or "copy" in name.lower()


def load(root: str | Path = DEFAULT_ROOT, originals_only: bool = True) -> list[ConjImage]:
    """originals_only=True: one file per distinct photo (preferring the file
    without a copy-style name). False: every file, augmented copies included."""
    root = Path(root)
    items = []
    for p in sorted(root.glob("*.png")):
        lab = _label(p.name)
        items.append(ConjImage(p, lab, f"{lab}-{_number(p.name)}", not is_augmented(p.name)))
    if not originals_only:
        return items
    best: dict[str, ConjImage] = {}
    for it in items:
        fp = fingerprint(it.path)
        if fp not in best or (it.original and not best[fp].original):
            best[fp] = it
    return sorted(best.values(), key=lambda it: it.path.name)


def fingerprint(path: Path) -> str:
    """Same value for an image and its 90-degree rotations / flips, and for the
    same crop pasted on a different-sized black canvas (foreground pixels only)."""
    img = cv2.imread(str(path))
    px = img.reshape(-1, 3)
    px = px[px.max(axis=1) > 15]
    packed = px.astype(np.uint32) @ np.array([1, 256, 65536], np.uint32)
    return hashlib.md5(np.sort(packed).tobytes()).hexdigest()
