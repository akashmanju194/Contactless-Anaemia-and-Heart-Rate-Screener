# Heart-rate tuning — TUNE half (29 recordings, 384 candidates)

Selection: max useful % = 30 s measurements giving a result within 5 BPM / all measurements. Tune-half numbers are optimistic (chosen on this data); see hr_tuning.md for the test half.

## Top 12 + legacy + current live default

| rank | setting | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-sec coverage % | per-sec MAE gated | per-sec ≤5 gated % |
|---|---|---|---|---|---|---|---|---|
| 1 | POS, 10 s, skin off, regions live+face, agreement gate, show all results | 73.3 | 82.6 | 88.7 | 4.7 | 55.4 | 3.9 | 90.2 |
| 2 | POS, 10 s, skin off, regions live+face, show all results | 71.4 | 87.6 | 81.6 | 7.6 | 58.4 | 5.3 | 86.4 |
| 3 | POS, 10 s, skin on, regions live+face, show all results | 69.6 | 87.6 | 79.4 | 9.0 | 55.5 | 5.4 | 85.8 |
| 4 | POS, 10 s, skin off, regions live+face, agreement gate, smoothed, show all results | 69.6 | 76.4 | 91.1 | 3.4 | 54.5 | 2.8 | 92.3 |
| 5 | POS, 10 s, skin off, regions face, show all results | 69.6 | 73.9 | 94.1 | 2.3 | 45.9 | 2.4 | 94.3 |
| 6 | POS, 10 s, skin on, regions live+face, agreement gate, show all results | 68.3 | 78.9 | 86.6 | 5.3 | 52.3 | 3.8 | 90.0 |
| 7 | POS, 10 s, skin off, regions live+face, smoothed, show all results | 68.3 | 82.6 | 82.7 | 6.2 | 57.3 | 4.0 | 89.0 |
| 8 | POS, 10 s, skin on, regions live+face, smoothed, show all results | 67.7 | 83.9 | 80.7 | 7.3 | 54.8 | 4.1 | 88.4 |
| 9 | POS, 10 s, skin on, regions live+face, agreement gate, smoothed, show all results | 67.7 | 75.8 | 89.3 | 3.3 | 51.4 | 2.7 | 92.1 |
| 10 | POS, 10 s, skin on, regions face, show all results | 65.8 | 71.4 | 92.2 | 2.8 | 42.0 | 2.4 | 94.2 |
| 11 | POS, 10 s, skin on, regions face, smoothed, show all results | 65.8 | 71.4 | 92.2 | 2.5 | 41.1 | 2.2 | 94.0 |
| 12 | POS, 10 s, skin off, regions face, smoothed, show all results | 64.6 | 71.4 | 90.4 | 2.5 | 45.4 | 2.0 | 94.9 |
| 20 | **legacy / old defaults** (POS, 10 s, skin on, regions live, show all results) | 59.0 | 79.5 | 74.2 | 9.5 | 42.1 | 6.1 | 83.3 |
| 1 | **round-1 choice = current live default** | 73.3 | 82.6 | 88.7 | 4.7 | 55.4 | 3.9 | 90.2 |

## One knob at a time

| change from legacy settings (one at a time) | useful % | shown % | ≤5 BPM of shown % |
|---|---|---|---|
| (none) | 59.0 | 79.5 | 74.2 |
| CHROM instead of POS | 35.4 | 67.1 | 52.8 |
| 15 s window | 29.8 | 32.3 | 92.3 |
| 20 s window | 14.3 | 14.3 | 100.0 |
| skin filter off | 61.5 | 80.1 | 76.7 |
| + face oval region | 69.6 | 87.6 | 79.4 |
| face oval only | 65.8 | 71.4 | 92.2 |
| agreement gate | 59.0 | 69.6 | 84.8 |
| smoothing | 57.8 | 73.9 | 78.2 |
| show high/medium only | 47.2 | 51.6 | 91.6 |
