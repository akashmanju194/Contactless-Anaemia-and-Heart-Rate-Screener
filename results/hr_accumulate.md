# Heart rate: adding up evidence vs the old 30-second rule

MCD-rPPG test patients, 29 recordings, 116 attempts per condition (a new attempt starts every 30 s). Settings were picked on the tune patients only. **Correct** = within 5 BPM of the finger sensor. The noise conditions are simulated on recorded colour traces; they are not webcam recordings.

The old rule gives up at 30 s; "old + retry" allows it a second 30 s, the same time budget as the new rule.

| condition | rule | gives a number | of those, correct | correct, all attempts | mean error (BPM) | mean time (s) |
|---|---|---:|---:|---:|---:|---:|
| study camera, as recorded | old | 64% | 95% | 60% | 1.9 | 30 |
| study camera, as recorded | old + retry | 70% | 93% | 65% | 2.6 | 41 |
| study camera, as recorded | **new** | 86% | 94% | 81% | 3.2 | 28 |
| light noise (0.4%) | old | 54% | 97% | 53% | 1.6 | 30 |
| light noise (0.4%) | old + retry | 59% | 97% | 58% | 1.6 | 44 |
| light noise (0.4%) | **new** | 85% | 96% | 82% | 2.6 | 29 |
| webcam-like noise (1%) | old | 26% | 100% | 26% | 0.7 | 30 |
| webcam-like noise (1%) | old + retry | 33% | 97% | 32% | 0.9 | 52 |
| webcam-like noise (1%) | **new** | 73% | 98% | 72% | 0.9 | 37 |
| heavy noise (2%) | old | 4% | 100% | 4% | 1.9 | 30 |
| heavy noise (2%) | old + retry | 7% | 100% | 7% | 1.4 | 59 |
| heavy noise (2%) | **new** | 58% | 93% | 53% | 2.1 | 50 |
| 15 fps with jitter | old | 55% | 97% | 53% | 1.1 | 30 |
| 15 fps with jitter | old + retry | 59% | 96% | 56% | 1.3 | 43 |
| 15 fps with jitter | **new** | 85% | 93% | 79% | 3.8 | 30 |
| looks away for 2 s | old | 58% | 97% | 56% | 1.4 | 30 |
| looks away for 2 s | old + retry | 68% | 95% | 65% | 2.1 | 43 |
| looks away for 2 s | **new** | 87% | 95% | 83% | 2.9 | 35 |
| 1% noise + 15 fps + looks away | old | 16% | 95% | 16% | 3.3 | 30 |
| 1% noise + 15 fps + looks away | old + retry | 19% | 95% | 18% | 2.9 | 55 |
| 1% noise + 15 fps + looks away | **new** | 65% | 95% | 61% | 1.8 | 48 |

Share of single 10 s windows passing the old quality gate: study camera, as recorded 57%, light noise (0.4%) 48%, webcam-like noise (1%) 24%, heavy noise (2%) 7%, 15 fps with jitter 51%, looks away for 2 s 55%, 1% noise + 15 fps + looks away 15%. Real sessions on this Mac's webcam (December, four sessions): 4-18%.

## New rule by true heart rate and by confidence (study camera, as recorded)

| group | attempts | gives a number | of those, correct | correct, all attempts |
|---|---:|---:|---:|---:|
| up to 90 BPM | 59 | 97% | 100% | 97% |
| 90 to 105 | 45 | 73% | 91% | 67% |
| above 105 | 12 | 83% | 70% | 58% |
| high confidence | 89 | 100% | 98% | 98% |
| medium confidence | 11 | 100% | 64% | 64% |
