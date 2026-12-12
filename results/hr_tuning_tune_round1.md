# Heart-rate tuning — TUNE half (29 recordings, 384 candidates)

> **Round 1 (superseded).** Scored against a reference that, in 6 MCD recordings, counted each heartbeat twice for parts of the recording (PPG dicrotic bumps; fixed in eval/datasets/ppg_hr.py). Kept as measured. Current numbers: hr_tuning.md / hr_tuning_tune.md.

Selection: max useful % = 30 s measurements giving a result within 5 BPM / all measurements. Tune-half numbers are optimistic (chosen on this data); see hr_tuning.md for the test half.

## Top 12 + live defaults

| rank | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated | per-sec ≤5 gated % |
|---|---|---|---|---|---|---|---|---|
| 1 | POS, 10 s, skin off, regions live+face, agreement gate, show all results | 67.1 | 82.6 | 81.2 | 7.8 | 55.4 | 8.8 | 80.8 |
| 2 | POS, 10 s, skin off, regions live+face, show all results | 65.8 | 87.6 | 75.2 | 10.5 | 58.4 | 10.0 | 77.6 |
| 3 | POS, 10 s, skin off, regions face, show all results | 65.2 | 73.9 | 88.2 | 5.7 | 45.9 | 7.6 | 84.3 |
| 4 | POS, 10 s, skin off, regions live+face, agreement gate, smoothed, show all results | 64.6 | 76.4 | 84.6 | 6.7 | 54.5 | 8.0 | 83.2 |
| 5 | POS, 10 s, skin on, regions live+face, show all results | 64.0 | 87.6 | 73.0 | 11.9 | 55.5 | 10.2 | 77.2 |
| 6 | POS, 10 s, skin on, regions live+face, smoothed, show all results | 63.4 | 83.9 | 75.6 | 10.3 | 54.8 | 9.0 | 79.9 |
| 7 | POS, 10 s, skin on, regions live+face, agreement gate, smoothed, show all results | 63.4 | 75.8 | 83.6 | 6.6 | 51.4 | 7.9 | 83.1 |
| 8 | POS, 10 s, skin off, regions live+face, smoothed, show all results | 63.4 | 82.6 | 76.7 | 9.2 | 57.3 | 9.0 | 80.3 |
| 9 | POS, 10 s, skin on, regions live+face, agreement gate, show all results | 62.7 | 78.9 | 79.5 | 8.5 | 52.3 | 8.9 | 80.7 |
| 10 | POS, 10 s, skin on, regions face, smoothed, show all results | 61.5 | 71.4 | 86.1 | 6.0 | 41.1 | 7.3 | 85.2 |
| 11 | POS, 10 s, skin on, regions face, show all results | 60.9 | 71.4 | 85.2 | 6.3 | 42.0 | 7.8 | 84.2 |
| 12 | POS, 10 s, skin off, regions face, smoothed, show all results | 60.9 | 71.4 | 85.2 | 5.9 | 45.4 | 7.1 | 85.9 |
| 22 | **live defaults** (POS, 10 s, skin on, regions live, show all results) | 54.7 | 79.5 | 68.8 | 12.2 | 42.1 | 11.2 | 74.5 |

## One knob at a time

| change from live defaults (one at a time) | useful % | shown % | ≤5 BPM of shown % |
|---|---|---|---|
| (none) | 54.7 | 79.5 | 68.8 |
| CHROM instead of POS | 32.9 | 67.1 | 49.1 |
| 15 s window | 27.3 | 32.3 | 84.6 |
| 20 s window | 13.7 | 14.3 | 95.7 |
| skin filter off | 57.8 | 80.1 | 72.1 |
| + face oval region | 64.0 | 87.6 | 73.0 |
| face oval only | 60.9 | 71.4 | 85.2 |
| agreement gate | 54.7 | 69.6 | 78.6 |
| smoothing | 53.4 | 73.9 | 72.3 |
| show high/medium only | 43.5 | 51.6 | 84.3 |
