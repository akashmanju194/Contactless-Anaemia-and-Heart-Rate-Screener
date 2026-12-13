"""Eyes-defy-anemia loader (Italy + India).

Dataset readme (in data/eyes_defy/Dataset anemia.docx) asks users to cite:
  - R. Maglietta, M. E. Griseta, F. Clemente, A. Guarini, G. Dimauro,
    "Advances in the Automated Diagnosis of Anemia: a shared Eyes-defy-anemia
    dataset and a novel non-invasive system with machine learning"
  - G. Dimauro et al., Appl. Sci. 2020, 10, 4804, doi:10.3390/app10144804
  - G. Dimauro, L. Simone, Electronics 2020, 9, 997, doi:10.3390/electronics9060997

Layout: <Country>/<Number>/<photo>.jpg plus RGBA cut-outs
<photo>_palpebral.png, _forniceal.png, _forniceal_palpebral.png (mostly saved
at 1067x800, a quarter of the 3984x2988 photo). Two styles: transparent
background (alpha marks the region), or, for Italy 1-31, an opaque cut-out on
pure white (non-white pixels are the region). The loader accepts a mask only
if the region's colours match the photo.
<Country>/<Country>.xlsx: Number, Hgb (g/dL), Gender, Age, Note.
Photos: Samsung S6 + a magnifying attachment with its own white LED, so
lighting is standardised (unlike our webcam).

*** RULE (changed 2026-12-13 by the user): INDIA IS NOW TRAINING DATA. ***
Until 2026-12-13 India was a held-out test set. The user decided to train the
anemia model on it (SEWA is no longer awaited), tested by person-level
cross-validation only (eval/anemia_india.py). There is no untouched Indian
test set any more. load("india") still needs held_out_ok=True so every use is
deliberate, and each load is still appended to eval/logs/heldout_access.log.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tracks.hemoglobin.who import is_anemic, who_threshold

from .xlsx import read_first_sheet

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "data" / "eyes_defy"
TRAIN_SPLITS = ("italy",)
HELD_OUT_SPLITS = ("india",)
ACCESS_LOG = ROOT / "eval" / "logs" / "heldout_access.log"


class HeldOutError(PermissionError):
    pass


@dataclass
class EyeRecord:
    country: str
    number: int
    hb: float
    sex: str
    age: float
    photo: Path
    palpebral: Path | None
    note: str

    @property
    def subject(self) -> str:
        return f"{self.country}-{self.number}"

    @property
    def who_threshold(self) -> float:
        return who_threshold(self.age, self.sex)

    @property
    def anemic(self) -> int:
        return int(is_anemic(self.hb, self.age, self.sex))

    def palpebral_pixels(self, erode_px: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """(BGR cut-out image, boolean mask) of the palpebral conjunctiva.
        Edge pixels are eroded away, as for the Ghana crops."""
        m = read_cutout(self.palpebral)
        mask = cutout_mask(m).astype(np.uint8)
        if erode_px:
            mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        return m[..., :3].copy(), mask.astype(bool)


def read_cutout(png: Path) -> np.ndarray | None:
    """Read a cut-out PNG as 8-bit (one India file is 16-bit)."""
    m = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    if m is not None and m.dtype == np.uint16:
        m = (m >> 8).astype(np.uint8)
    return m


def cutout_mask(m: np.ndarray) -> np.ndarray:
    """Region of a cut-out PNG: alpha if it varies, else non-white pixels."""
    if m.ndim == 3 and m.shape[2] == 4 and np.unique(m[..., 3]).size > 1:
        return m[..., 3] > 127
    return ~np.all(m[..., :3] == 255, axis=2)


def check_cutout(png: Path, photo: Path) -> str | None:
    """None if the cut-out is a plausible region of the photo, else the reason."""
    m = read_cutout(png)
    if m is None or m.ndim != 3:
        return "unreadable cut-out"
    mask = cutout_mask(m)
    frac = mask.mean()
    if not 0.002 < frac < 0.5:
        return f"region covers {frac:.1%} of the image"
    img = cv2.imread(str(photo))
    small = cv2.resize(img, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(m[..., :3][mask].astype(int) - small[mask].astype(int)).mean()
    if diff > 15:
        return f"cut-out colours differ from the photo (mean {diff:.0f} levels)"
    return None


def _num(x) -> float:
    try:
        return float(str(x).replace(",", ".").strip())
    except ValueError:
        return math.nan


def load(split: str, root: str | Path = DEFAULT_ROOT, *, held_out_ok: bool = False,
         purpose: str = "") -> tuple[list[EyeRecord], list[str]]:
    """Records with Hb, age, sex and a usable palpebral mask, plus a list of
    reasons for anything skipped."""
    split = split.lower()
    if split in HELD_OUT_SPLITS:
        if not held_out_ok:
            raise HeldOutError(f"'{split}' is the held-out test set: pass held_out_ok=True only for final "
                               "evaluation of frozen models (never for training, tuning or feature selection)")
        caller = inspect.stack()[1]
        ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ACCESS_LOG.open("a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{split}\t{Path(caller.filename).name}\t{purpose}\n")
    elif split not in TRAIN_SPLITS:
        raise ValueError(f"unknown split {split!r}")

    country = split.capitalize()
    base = Path(root) / country
    rows = read_first_sheet(base / f"{country}.xlsx")
    records, skipped = [], []
    for r in rows[1:]:
        n = _num(r.get("A", ""))
        if math.isnan(n):
            continue
        n = int(n)
        hb, age, sex = _num(r.get("B", "")), _num(r.get("D", "")), r.get("C", "").strip()
        folder = base / str(n)
        photos = sorted(folder.glob("*.jpg")) if folder.exists() else []
        masks = [p for p in folder.glob("*_palpebral.png") if "forniceal" not in p.name] if folder.exists() else []
        if math.isnan(hb):
            skipped.append(f"{country}-{n}: no Hb value")
            continue
        if not photos or not masks:
            skipped.append(f"{country}-{n}: no photo or palpebral mask")
            continue
        problem = check_cutout(masks[0], photos[0])
        if problem:
            skipped.append(f"{country}-{n}: palpebral mask unusable ({problem})")
            continue
        records.append(EyeRecord(country, n, hb, sex, age, photos[0], masks[0], r.get("E", "").strip()))
    return records, skipped
