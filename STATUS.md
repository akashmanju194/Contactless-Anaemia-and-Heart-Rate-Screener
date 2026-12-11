# STATUS — contactless anemia + vitals screener

Updated 2026-12-11. Full tables in `results/`; datasets in `data/README_local.md` (local only). Heart rate tuned offline (results below); live defaults unchanged until approved.

## Track 1 — heart rate (M1 baseline, live defaults)

| data | videos | shown % | MAE shown (BPM) | ≤5 BPM shown % | mean SNR dB | 30 s measurement ≤5 BPM % | high-confidence ≤5 BPM % (n) |
|---|---|---|---|---|---|---|---|
| UBFC rest | 1 | 100 | 2.5 | 90 | 6.5 | 100 | 100 (1) |
| MCD rest | 30 | 50 | 8.2 | 82 | 3.8 | 71 | 95 (56) |
| MCD post-exercise | 30 | 37 | 10.7 | 76 | 3.1 | 67 | 94 (36) |
| all | 61 | 44 | 9.2 | 79 | 3.5 | 70 | 95 (93) |

UCLA: ground truth only (no videos in the download), not run.

**Problems.** (1) Fails when the true HR is above ~90: median per-video error 4.2 BPM at HR ≤ 90, 21.7 at 90–105, 46.6 above 105; estimates stay at 65–80. A full-length spectrum shows the pulse is *missing* from the face-colour signal in these videos (5% of power at the true HR = noise, vs 47–57% on a good video), so better peak-picking won't fix it. (2) Two MCD references are broken (1292_before, 1156_after). (3) M1 exit target (≥ 80% within 5 BPM) not met: 70%. Showing only high/medium-confidence results gives 88%, but a result only 52% of the time. (4) Only 1 UBFC subject.

**Tuning (2026-12-11, `results/hr_tuning.md`).** 30 MCD patients split by patient into tune/test halves (balanced by heart rate). 384 settings scored on the tune half; the winner was frozen, then scored once on the test half:

| test half (29 MCD recordings) | useful % | shown % | ≤5 BPM of shown % | meas MAE |
|---|---|---|---|---|
| live defaults | 57.3 | 75.8 | 75.6 | 9.6 |
| tuned: skin filter off + whole-face region + agreement gate | 65.6 | 77.1 | **85.1** | 6.8 |

The M1 exit target (≥ 80% of shown measurements within 5 BPM) is met on the test half. Heart rates ≤ 90: 97.5%. Rates above 105 BPM still fail (0%). **Defaults are not changed yet, pending your approval.**

**Next:** if approved, switch the live defaults. Then make the app say "retry" instead of guessing when the rate looks high and the signal is weak. Test that live with the oximeter, and get UBFC/UCLA for more fast-heart-rate data.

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
