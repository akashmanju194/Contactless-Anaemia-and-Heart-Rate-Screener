# Heart-rate tuning — TEST half (held out from tuning)

> **Round 1 (superseded).** Scored against a reference that, in 6 MCD recordings, counted each heartbeat twice for parts of the recording (PPG dicrotic bumps; fixed in eval/datasets/ppg_hr.py). Kept as measured. Current numbers: hr_tuning.md / hr_tuning_tune.md.

Frozen choice (picked on the tune half, 384 candidates): POS, 10 s, skin off, regions live+face, agreement gate, show all results. Tune-half useful % was 67.1.

useful % = 30 s measurements giving a result within 5 BPM, out of all measurements. M1 exit target: ≥ 80% of shown results within 5 BPM.

| test data | recordings | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated |
|---|---|---|---|---|---|---|---|---|
| MCD rest | 14 | live defaults | 64.9 | 80.5 | 80.6 | 6.6 | 55.9 | 4.3 |
| MCD rest | 14 | tuned (frozen) | 70.1 | 80.5 | 87.1 | 6.0 | 63.6 | 2.3 |
| MCD post-exercise | 15 | live defaults | 50.0 | 71.2 | 70.2 | 12.9 | 38.7 | 8.0 |
| MCD post-exercise | 15 | tuned (frozen) | 61.2 | 73.8 | 83.1 | 7.7 | 49.4 | 5.1 |
| MCD all | 29 | live defaults | 57.3 | 75.8 | 75.6 | 9.6 | 47.0 | 5.9 |
| MCD all | 29 | tuned (frozen) | 65.6 | 77.1 | 85.1 | 6.8 | 56.2 | 3.6 |
| UBFC (1 subject) | 1 | live defaults | 100.0 | 100.0 | 100.0 | 1.9 | 100.0 | 2.5 |
| UBFC (1 subject) | 1 | tuned (frozen) | 100.0 | 100.0 | 100.0 | 1.9 | 100.0 | 2.6 |

## Test half by true heart rate (MCD)

| reference HR | recordings | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE |
|---|---|---|---|---|---|---|
| ≤ 90 BPM | 15 | live defaults | 86.7 | 95.2 | 91.1 | 2.3 |
| ≤ 90 BPM | 15 | tuned | 95.2 | 97.6 | 97.5 | 1.5 |
| 90–105 | 11 | live defaults | 31.0 | 53.4 | 58.1 | 14.4 |
| 90–105 | 11 | tuned | 41.4 | 56.9 | 72.7 | 10.1 |
| > 105 | 3 | live defaults | 0.0 | 56.2 | 0.0 | 56.9 |
| > 105 | 3 | tuned | 0.0 | 43.8 | 0.0 | 52.9 |

Notes: tuning fixes nothing above 105 BPM (the pulse is missing from the colour signal there, see m1_baseline.md) and still shows wrong results 44% of the time. Longer windows (15/20 s) were tested with the same 3.5 dB gate, which was calibrated for 10 s; a window-specific gate might change their ranking. Tune-half details: hr_tuning_tune.md.
