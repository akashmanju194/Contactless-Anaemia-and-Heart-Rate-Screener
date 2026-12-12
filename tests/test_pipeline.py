"""Synthetic checks for the rPPG signal chain (no camera or model needed).

    python -m tests.test_pipeline

We fake a skin-colour trace: a constant skin tone, a tiny pulse that is
strongest in green (as real blood absorption is), slow lighting drift,
intensity "motion" spikes that hit all channels equally, sensor noise,
and jittery frame timing. POS should recover the pulse rate.
"""

from __future__ import annotations

import numpy as np

from tracks.heart_rate import HeartRateEstimator

SKIN_RGB = np.array([180.0, 120.0, 100.0])
PULSE_DIR = np.array([0.33, 0.77, 0.53])  # relative pulse strength per channel (R, G, B)


def synth_trace(bpm: float, seconds: float = 12.0, fps: float = 30.0, pulse_amp: float = 0.003,
                noise: float = 0.002, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.8, 1.2, int(seconds * fps)) / fps)  # jittery timestamps
    pulse = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * np.sin(4 * np.pi * bpm / 60 * t)
    drift = 0.03 * np.sin(2 * np.pi * 0.05 * t)                       # slow light change
    motion = np.zeros_like(t)
    for c in rng.uniform(1, seconds - 1, 4):                          # brief head moves
        motion += 0.02 * np.exp(-((t - c) / 0.15) ** 2)
    intensity = 1 + drift + motion
    rgb = SKIN_RGB * intensity[:, None] * (1 + pulse_amp * pulse[:, None] * PULSE_DIR)
    rgb += rng.normal(0, noise * SKIN_RGB, rgb.shape)
    return t, rgb


def synth_regions(bpm, region_settings: dict[str, dict], seed=0):
    """Several regions on one timeline, plus their average as "all" (like the app)."""
    t = None
    regions = {}
    for i, (name, kw) in enumerate(region_settings.items()):
        ti, rgb = synth_trace(bpm, seed=seed * 10 + i, **kw)
        t = ti if t is None else t
        regions[name] = rgb
    regions["all"] = np.mean(list(regions.values()), axis=0)
    return t, regions


def run(t, rgb):
    est = HeartRateEstimator(window_sec=10.0)  # default threshold
    for i, ti in enumerate(t):
        est.add_sample(ti, {k: v[i] for k, v in rgb.items()} if isinstance(rgb, dict) else rgb[i])
    return est.estimate()


def test_good_conditions_are_accurate_and_reliable():
    for bpm in (50, 72, 95, 130, 170):
        r = run(*synth_trace(bpm, noise=0.0005, seed=bpm))
        print(f"  true {bpm:3d} BPM -> est {r.bpm:6.1f} BPM, SNR {r.snr_db:+5.1f} dB, reliable={r.reliable}")
        assert abs(r.bpm - bpm) < 3.0, (bpm, r.bpm)
        assert r.reliable


def test_noisier_signal_still_finds_rate():
    for bpm in (50, 72, 95, 130):
        r = run(*synth_trace(bpm, noise=0.001, seed=bpm))
        print(f"  true {bpm:3d} BPM -> est {r.bpm:6.1f} BPM, SNR {r.snr_db:+5.1f} dB, reliable={r.reliable}")
        assert abs(r.bpm - bpm) < 3.0, (bpm, r.bpm)


def test_best_region_is_chosen():
    """One clean cheek, two noisy regions: averaging all three dilutes the
    pulse, so picking the clean region should win."""
    for bpm in (60, 85):
        t, regions = synth_regions(bpm, {
            "forehead": dict(noise=0.006),
            "left_cheek": dict(noise=0.0007),
            "right_cheek": dict(noise=0.006),
        }, seed=bpm)
        r = run(t, regions)
        snrs = ", ".join(f"{k} {v:+.1f}" for k, v in r.roi_snr.items())
        print(f"  true {bpm} -> {r.bpm:.1f} via {r.roi} ({snrs})")
        assert r.roi == "left_cheek"
        assert r.roi_snr["left_cheek"] > r.roi_snr["all"]
        assert abs(r.bpm - bpm) < 3.0 and r.reliable


def test_noise_is_flagged_unreliable():
    """Picking the best of 4 noisy regions inflates SNR (more chances for a
    lucky peak), so the gate must still reject almost all pure-noise windows."""
    results = [run(*synth_regions(72, {n: dict(pulse_amp=0.0, noise=0.004)
                                       for n in ("forehead", "left_cheek", "right_cheek")},
                                  seed=200 + s)) for s in range(60)]
    snrs = np.array([r.snr_db for r in results])
    false_ok = np.mean([r.reliable for r in results])
    print(f"  pure noise, best of 4: median {np.median(snrs):+.1f} dB, max {snrs.max():+.1f} dB, "
          f"passed gate {false_ok * 100:.0f}%")
    assert false_ok <= 0.07


def test_region_with_missing_frames_is_skipped():
    t, regions = synth_regions(72, {"forehead": dict(noise=0.0005), "left_cheek": dict(noise=0.0005)})
    regions["left_cheek"][::3] = np.nan  # a third of frames missing
    r = run(t, regions)
    assert "left_cheek" not in r.roi_snr and abs(r.bpm - 72) < 3.0


def test_not_ready_before_window_full():
    t, rgb = synth_trace(72, seconds=5.0)
    assert run(t, rgb) is None


def test_skin_filter_rejects_hair_and_glare():
    from tracks.heart_rate.roi import _skin_mean
    rng = np.random.default_rng(0)
    skin = np.clip(rng.normal([190, 140, 120], 4, (800, 3)), 0, 255)
    hair = np.clip(rng.normal([30, 25, 20], 3, (150, 3)), 0, 255)
    glare = np.full((50, 3), 250.0)
    pixels = np.vstack([skin, hair, glare]).astype(np.uint8)
    mean, kept = _skin_mean(pixels)
    print(f"  kept {kept}/{len(pixels)}, mean {np.round(mean)} vs true skin {np.round(skin.mean(0))}")
    assert np.all(np.abs(mean - skin.mean(axis=0)) < 3)


def test_chrom_option_finds_rate():
    """CHROM (optional, not the default) also recovers the rate across the band."""
    for bpm in (55, 80, 120, 160):
        t, rgb = synth_trace(bpm, noise=0.0005, seed=bpm + 1)
        est = HeartRateEstimator(window_sec=10.0, method="chrom")
        for ti, x in zip(t, rgb):
            est.add_sample(ti, x)
        r = est.estimate()
        print(f"  CHROM true {bpm} -> {r.bpm:.1f} BPM, SNR {r.snr_db:+.1f}")
        assert abs(r.bpm - bpm) < 3.0, (bpm, r.bpm)
    assert HeartRateEstimator().method == "pos"            # POS stays the default method


def test_agreement_gate():
    """With the gate on, a lone region's peak is not shown; a peak two regions share is."""
    from tracks.heart_rate.profiles import get_profile
    p = get_profile()                                       # default profile
    t, clean = synth_trace(80, noise=0.0005, seed=7)
    _, other = synth_trace(80, noise=0.0005, seed=8)
    _, noise = synth_trace(80, pulse_amp=0.0, noise=0.004, seed=9)
    for regions, expect in (({"forehead": clean, "left_cheek": other}, True),   # two agree
                            ({"forehead": clean, "left_cheek": noise}, False)): # only one has a pulse
        est = HeartRateEstimator(window_sec=p.window_sec, agreement_bpm=p.agreement_bpm)
        for i, ti in enumerate(t):
            est.add_sample(ti, {k: v[i] for k, v in regions.items()})
        r = est.estimate()
        print(f"  regions {list(regions)}: {r.bpm:.1f} BPM, SNR {r.snr_db:+.1f}, reliable={r.reliable}")
        assert abs(r.bpm - 80) < 3.0 and r.snr_db >= p.snr_threshold_db
        assert r.reliable is expect


def test_profiles():
    from tracks.heart_rate.profiles import DEFAULT_PROFILE, PROFILES, get_profile
    assert DEFAULT_PROFILE == "tuned" and get_profile().name == "tuned"
    tuned, legacy = PROFILES["tuned"], PROFILES["legacy"]
    # tuned = eval/splits/hr_choice.json (frozen on the tune half)
    import json
    from pathlib import Path
    ch = json.loads((Path(__file__).resolve().parents[1] / "eval/splits/hr_choice.json").read_text())
    assert (tuned.method, tuned.window_sec, tuned.skin_filter) == (ch["core"]["method"], ch["core"]["window"],
                                                                  ch["core"]["skin"])
    assert tuned.snr_threshold_db == ch["policy"]["snr_db"]
    assert tuned.face_region == ("face" in ch["policy"]["regions"])
    assert (tuned.agreement_bpm is not None) == ch["policy"]["agreement"]
    # legacy = the settings before tuning
    assert (legacy.method, legacy.window_sec, legacy.snr_threshold_db, legacy.skin_filter,
            legacy.face_region, legacy.agreement_bpm) == ("pos", 10.0, 3.5, True, False, None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all passed")
