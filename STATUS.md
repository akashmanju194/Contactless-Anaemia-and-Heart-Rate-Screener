# STATUS — contactless anemia + vitals screener

Updated 2026-12-12. Full tables in `results/`; datasets in `data/README_local.md` (local only). **M1 (heart rate) is frozen.**

## Track 1 — heart rate: M1 frozen (2026-12-12)

**Live default = `tuned` profile:** POS, 10 s window, skin filter off, whole-face oval as an extra region, and an agreement gate (another region within 5 BPM). `python -m app.live_hr --profile legacy` gives the old settings.

**Data.** All 30 tune/test subjects are **MCD-rPPG** patients (FullHD webcam, one rest and one post-exercise video each). They are split by patient, 15 to tune and 15 to test, balanced by heart rate. UBFC (1 subject) is test only. UCLA has ground truth only, no videos. 2 recordings with broken references are not scored.

| test half (29 MCD recordings) | useful % | shown % | ≤5 BPM of shown % | meas MAE | per-second coverage % |
|---|---|---|---|---|---|
| legacy (old defaults) | 57.3 | 75.8 | 75.6 | 9.6 | 47.0 |
| **tuned (live default)** | 65.6 | 77.1 | **85.1** | 6.8 | 56.2 |

The M1 exit target (≥ 80% of shown measurements within 5 BPM) is met on held-out patients. By true heart rate (tuned):
- ≤ 90 BPM: 97.5% (15 recordings, 9 patients).
- 90–105: 72.7% (11, 8).
- **> 105: 0%** (3 recordings, 2 patients). It still shows a wrong number 44% of the time.

UBFC: 100%. Tables: `results/hr_tuning.md`, `hr_tuning_tune.md`; pre-tuning baseline (61 videos): `m1_baseline.md`.

**Reference fix.** In 6 MCD recordings the PPG reference counted each beat twice in places (a small second bump in the pulse wave), so it jumped to double, e.g. 1259_before at rest: 0.72 s intervals → 0.36 s. Peaks must now be ≥ 30% as prominent as nearby beats. The rule was set on tune-half PPG and applied unchanged everywhere. The tune half's ">105 BPM" group dropped from 8 to 4 recordings, and this explains the 2 references already excluded (they stay excluded). Re-tuning picked the same setting, and the test half came out the same. Round-1 files: `*_round1.*`.

**Why > 105 BPM fails** (tune half only):
- (a) Not the band-pass (150 BPM passes at gain 0.89), and not mainly the gate: its harmonic bonus favours low rates by only 0.3 dB, while right answers above 105 have 4.6 dB less SNR than at rest. The pulse is weak.
- (b) Half-rate lock in 25% of seconds. Most wrong answers spread over 50–80 BPM, so there's no single clear cause and no algorithm change.
- (c) Too few fast videos to judge: 3 test and 4 tune recordings.

**After M1 (not started):**
- Say "retry" instead of a number when the rate may be high and the signal is weak.
- A live test with the oximeter (you).
- More fast-heart-rate data (UBFC, UCLA videos).

## Track 2 — hemoglobin (M2 baseline, colour features)

| train → test | n (anemic) | model | result | baseline |
|---|---|---|---|---|
| Ghana, 5-fold by patient | 514 (291) | random forest | AUC 0.80, sens 80%, spec 68% | AUC 0.50 |
| Ghana → Italy | 120 (23) | logistic reg. | AUC 0.91, sens 83%, spec 91%* | — |
| Ghana → **India (held-out)** | 93 (66) | logistic reg. | AUC 0.59, sens 27%, spec 78% | — |
| Italy, 5-fold by patient | 120 (23) | random forest | MAE 1.13 g/dL, r 0.69, sens 64%, spec 93% | mean: MAE 1.62 |
| Italy → **India (held-out)** | 93 (66) | random forest | MAE 1.71 g/dL, r 0.45, sens 65%, spec 44% | Italy mean: MAE 2.57 |

\*Confounded: Italy #1–31 are an earlier photo batch holding 21 of 23 anemic patients; colour alone tells the batches apart (AUC 0.88).

**Problems.** (1) Models trained elsewhere do poorly on Indian eyes: near chance from Ghana, weak from Italy. (2) The Ghana download has no Hb (labels only) and just 514 distinct photos (page says 710); keeping its rotated copies inflates accuracy to a false 99.9%. (3) Small, unbalanced training data (Italy 19% anemic vs India 71%).

**Rule:** Eyes-defy India is a held-out test set, enforced in the loader and logged. Used once so far.

**Next (M3):** sclera white-reference colour correction to remove camera/lighting shifts. Evaluate with Italy CV within batches, then on India once frozen (2nd logged access).

## Part C — conjunctiva segmentation (547 images, 2 annotators)

| comparison | Dice mean | Dice median | % images Dice ≥ 0.8 |
|---|---|---|---|
| annotator 1 vs annotator 2 | 0.73 | 0.74 | 22 |
| a* Otsu threshold vs annotator 1 / 2 | 0.43 / 0.53 | 0.40 / 0.52 | 7 / 12 |
| whole eyelid box vs annotator 1 | 0.17 | 0.16 | 0 |

**Problems.** The annotators disagree systematically: annotator 2's region is ~1.6× larger and contains annotator 1's. The threshold spills onto pink lid skin and the inner eye corner (predicted area 3.9× too big). **Next:** constrain the region (between the lower lid margin and iris, from face landmarks) and add saturation/brightness limits. Tune on half the images, test on the other half. Overlay figures stay local (`results/figures/`, gitignored).

## Open items
- Commit e42126e still has a Claude co-author line; removing it needs a one-time force-push (your call).
