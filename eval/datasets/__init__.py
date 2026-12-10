"""Dataset loaders with a common interface (see base.py)."""

from .base import Dataset, Recording
from .ubfc import UBFC

DATASETS = {"ubfc": UBFC}

__all__ = ["Dataset", "Recording", "UBFC", "DATASETS"]
