"""Named heart-rate settings for the live app and offline runs.

    tuned   (default) picked on the tune half of MCD-rPPG patients, checked once on
            the test half; see results/hr_tuning.md and eval/splits/hr_choice.json.
    legacy  the settings used up to M1 tuning (results/m1_baseline.md), kept so the
            app can switch back:  python -m app.live_hr --profile legacy
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HRProfile:
    name: str
    method: str = "pos"                # rPPG method: "pos" or "chrom"
    window_sec: float = 10.0           # analysis window
    snr_threshold_db: float = 3.5      # min SNR to show a BPM
    skin_filter: bool = True           # chroma skin filter + luma trim inside each region
    face_region: bool = False          # also offer the whole face oval as a candidate region
    agreement_bpm: float | None = None # show a BPM only if another region is within this many BPM


PROFILES: dict[str, HRProfile] = {
    "tuned": HRProfile("tuned", skin_filter=False, face_region=True, agreement_bpm=5.0),
    "legacy": HRProfile("legacy"),
}
DEFAULT_PROFILE = "tuned"


def get_profile(profile: HRProfile | str | None = None) -> HRProfile:
    if profile is None:
        profile = DEFAULT_PROFILE
    if isinstance(profile, HRProfile):
        return profile
    try:
        return PROFILES[profile]
    except KeyError:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}") from None
