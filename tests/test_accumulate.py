"""The add-up-the-evidence heart rate: same maths as the readable version, right on easy signals, silent on noise."""
import numpy as np

from tracks.heart_rate.accumulate import measure_trace, pos_signal
from tracks.heart_rate.pos import pos_bvp


def trace(bpm, seconds=62, fps=30.0, noise=.002, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    pulse = (.004 * np.sin(2 * np.pi * bpm / 60 * t))[:, None] * np.array([.35, 1, .6]) if bpm else 0
    make = lambda: np.array([150., 110, 95]) * (1 + pulse + rng.normal(0, noise, (len(t), 3)))
    return t, {"all": make(), "face": make()}


def test_fast_pos_matches_the_readable_one():
    x = np.random.default_rng(0).normal(100, 1, (330, 3))
    assert np.abs(pos_bvp(x, 30) - pos_signal(x)).max() < 1e-9


def test_rates_and_frame_rates():
    for bpm in (52, 72, 96, 130):
        for fps in (15, 30):
            m, took = measure_trace(*trace(bpm, fps=fps))
            assert m.bpm is not None and abs(m.bpm - bpm) <= 3 and took < 30, (bpm, fps, m.bpm, took)


def test_weak_signal_needs_longer_but_arrives():
    m, took = measure_trace(*trace(72, noise=.012))
    assert m.bpm is not None and abs(m.bpm - 72) <= 5, (m, took)


def test_noise_rarely_gets_a_number():
    given = [measure_trace(*trace(None, noise=.004, seed=s))[0] for s in range(20)]
    assert sum(m.confidence == "high" for m in given) == 0
    assert sum(m.bpm is not None for m in given) <= 2, [m.confidence for m in given]


def test_old_rule_shortcut_matches_the_estimator():
    """eval/accumulate_hr.py compares against a faster copy of the old rule; it must give the same answers."""
    from eval.accumulate_hr import ALL, old_rule
    from tracks.heart_rate.estimator import HeartRateEstimator
    from tracks.heart_rate.measurement import combine
    t, x = trace(72, seconds=31, noise=.006)
    rgb = {r: x["all"] if r != "face" else x["face"] for r in ALL}
    est, got, last = HeartRateEstimator(agreement_bpm=5.0), [], 0.0
    for i, ti in enumerate(t):
        est.add_sample(ti, {r: rgb[r][i] for r in ALL})
        if ti - last >= 1.0:
            last = ti
            e = est.estimate()
            if e:
                got.append((e.bpm, e.reliable))
    m = combine(*zip(*got))
    assert old_rule(t, rgb)[0] == (m.bpm if m.confidence in ("high", "medium") else None)
    assert abs(old_rule(t, rgb)[1] - m.pass_rate) < 1e-9
