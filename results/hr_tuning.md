# Heart-rate tuning — TEST half (held out from tuning)

Frozen choice (picked on the tune half, 384 candidates): POS, 10 s, skin off, regions live+face, agreement gate, show all results. Tune-half useful % was 73.3.

useful % = 30 s measurements giving a result within 5 BPM, out of all measurements. M1 exit target: ≥ 80% of shown results within 5 BPM. per-sec coverage % = share of 1 s estimates that passed the quality gate (a reading was on screen).

| test data | recordings | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated |
|---|---|---|---|---|---|---|---|---|
| MCD rest | 14 | legacy (old defaults) | 64.9 | 80.5 | 80.6 | 6.6 | 55.9 | 4.2 |
| MCD rest | 14 | re-tuned (frozen) = round-1 choice = current live default | 70.1 | 80.5 | 87.1 | 6.0 | 63.6 | 2.3 |
| MCD post-exercise | 15 | legacy (old defaults) | 50.0 | 71.2 | 70.2 | 12.9 | 38.7 | 8.0 |
| MCD post-exercise | 15 | re-tuned (frozen) = round-1 choice = current live default | 61.2 | 73.8 | 83.1 | 7.7 | 49.4 | 5.0 |
| MCD all | 29 | legacy (old defaults) | 57.3 | 75.8 | 75.6 | 9.6 | 47.0 | 5.9 |
| MCD all | 29 | re-tuned (frozen) = round-1 choice = current live default | 65.6 | 77.1 | 85.1 | 6.8 | 56.2 | 3.6 |
| UBFC (1 subject) | 1 | legacy (old defaults) | 100.0 | 100.0 | 100.0 | 1.9 | 100.0 | 2.5 |
| UBFC (1 subject) | 1 | re-tuned (frozen) = round-1 choice = current live default | 100.0 | 100.0 | 100.0 | 1.9 | 100.0 | 2.6 |

## Test half by true heart rate (MCD)

| reference HR (recording mean) | recordings (patients) | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % |
|---|---|---|---|---|---|---|---|
| ≤ 90 BPM | 15 (9) | legacy (old defaults) | 86.7 | 95.2 | 91.1 | 2.3 | 65.2 |
| ≤ 90 BPM | 15 (9) | re-tuned (frozen) = round-1 choice = current live default | 95.2 | 97.6 | 97.5 | 1.5 | 78.2 |
| 90–105 | 11 (8) | legacy (old defaults) | 31.0 | 53.4 | 58.1 | 14.4 | 29.7 |
| 90–105 | 11 (8) | re-tuned (frozen) = round-1 choice = current live default | 41.4 | 56.9 | 72.7 | 10.0 | 36.7 |
| > 105 | 3 (2) | legacy (old defaults) | 0.0 | 56.2 | 0.0 | 56.9 | 18.8 |
| > 105 | 3 (2) | re-tuned (frozen) = round-1 choice = current live default | 0.0 | 43.8 | 0.0 | 52.9 | 17.8 |
