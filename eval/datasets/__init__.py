"""Dataset loaders with a common interface (see base.py)."""

from .base import Dataset, Recording
from .mcd import MCD
from .ubfc import UBFC
from .ucla import UCLA

DATASETS = {"ubfc": UBFC, "mcd_rppg": MCD, "ucla": UCLA}

__all__ = ["Dataset", "Recording", "UBFC", "MCD", "UCLA", "DATASETS"]
