# STATUS — contactless anemia + vitals screener

Updated 2026-12-15. Full tables in `results/`; datasets in `data/README_local.md` (local only). **M1 (heart rate) is frozen. The complete screening app works end to end (`python -m app.screener`, or `--photo eye.jpg` for a phone photo) but has not yet been tried on a live camera.**

## The complete app (2026-12-13)

`python -m app.screener`: 30 s heart rate → eyelid photo → one result screen (heart rate, anemia risk, "Looks fine" / "Please get a blood test", "This is a screening tool, not a diagnosis."). No photo or video is saved (a test checks this).

| check (no live camera) | result |
|---|---|
| whole app, driven by a recorded face video + a dataset eye photo | ran start to finish; 72 BPM (true 72.1); eyelid scored; result screen shown |
| heart rate, "Please retry" unless confidence is high/medium, test half (29 MCD) | numbers shown 62% of the time, **97% of them within 5 BPM** (was 85% when every number was shown); above 105 BPM a wrong number now appears in 6% of attempts (was 44%) |
| eyelid "Please retake", 95 India photos shrunk to webcam size | too dark: 95/95 rejected; strongly blurred: 95/95 rejected; slightly blurred: 9/95 rejected; sharp: 0/95 rejected |

**Real phone photos (2026-12-15).** The first real one (half a face, yellow room light) failed with "inner eyelid not found": the colour split marked all the warm-lit skin as red (74% of the photo). Fixed:
- The app now finds the eyelid by a redness measure that ignores yellow light, plus the eye white above it, and crops from the full-size photo. No face landmarks. If that fails, the user drags a box around it.
- iPhone "Display P3" colours are converted correctly.
- **New light check:** that photo's colours were far outside the training photos, and the model would have said "Looks fine" with a meaningless score of 0.000. The app now says "Please retake the photo in daylight" instead.
- Checks: the photo now gives a correct outline, automatically and with a box; training regions and model results unchanged (213/213); ordinary faces wrongly accepted as eyelids fell from 119 to 5 of 120 images (the cut-off was set using these same faces).

**Stricter light check + box tool (2026-12-15, later).** More phone photos showed two faults, now fixed:
- The light check ignored the eye white, so greenish light could produce a confident "blood test" answer. It now judges the light by the eye white (should be near neutral) and refuses overexposed eyelids. Test: dataset photos re-lit 8 ways (`python -m eval.light_test`). Changed answers that got through fell from 393 (old check) to 43. Limits were set on these same photos.
- A hand-drawn box was still subject to the "red enough" rule, which refused shadowed (and would refuse pale) eyelids. A box is now trusted.

Weak spots: **photos 1.3x brighter still flipped 29 of the 55 answers that passed the check**, so the model itself is sensitive to exposure. The eye-white feature carries a large weight in an odd direction (a redder eyelid than eye white raises the score), which points to a fragile model. Ordinary phone photos will often be refused: none of four real ones passed, and none was taken in true daylight. A tight crop in yellow light can spill onto lid skin (press B). The user still confirms the green outline.

## Track 1 — heart rate: M1 frozen (2026-12-12)

**Live default = `tuned` profile:** POS, 10 s window, skin filter off, whole-face oval as an extra region, and an agreement gate (another region within 5 BPM). `python -m app.live_hr --profile legacy` gives the old settings.

**Data:** 30 MCD-rPPG patients split by patient, 15 to tune and 15 to test; UBFC (1 subject) test only.

| test half (29 MCD recordings) | ≤5 BPM of shown % | shown % | meas MAE |
|---|---|---|---|
| legacy (old defaults) | 75.6 | 75.8 | 9.6 |
| **tuned (live default)** | **85.1** | 77.1 | 6.8 |
| tuned + "Please retry" unless high/medium confidence (screener app) | **96.9** | 61.8 | 1.7 |

The M1 target (≥ 80%) is met on held-out patients. ≤ 90 BPM: 97.5%. 90–105: 72.7%. **> 105: 0%**: the pulse is too weak in the face colour, and there are only 3 test recordings. The app now says "Please retry" there almost every time. Details: `results/hr_tuning.md`.

**Next:** a live test with the oximeter (you), and more fast-heart-rate videos.

## Track 2 — anemia from eyelid colour (updated 2026-12-13)

**Your decision:** train on Eyes-defy India (no more waiting for SEWA). The fair test is 5-fold cross-validation by person, repeated 10 times: no one is tested by a model that saw them. There is **no independent Indian test set** now, so every India number below is a cross-validation estimate. The cut-off is set inside each training part to catch ~90% of anemic people.

**One-hour improvement attempt: before → after** (India, 93 people, 66 anemic):

| | finds anemic people | says healthy people are fine | flags everyone? | AUC |
|---|---|---|---|---|
| before: 7 eyelid-colour features, India only | 90% | 21% | 87% flagged | 0.65 |
| **after (app now): + eye-white comparison + reddest 5%, India + Italy training** | **89%** | **33%** | 82% flagged | **0.68** |
| experts' hand-drawn outline (for reference) | 90% | 33% | 83% flagged | 0.69 |

What was tried (full table and ROC curve: `results/anemia_experiments.md`; chart `results/anemia_roc.png` is made by the script and kept local):
- **Comparing the eyelid with the eye white** in the same photo helped most (AUC 0.65 → 0.67): lighting changes both, so the difference is steadier. An eye white was found in 100% of photos.
- **Reddest 5% of eyelid pixels:** no help on its own (0.64).
- **Adding Italy photos to training:** hurt the old model (0.62) but helped slightly with the eye-white features (0.68, the best). Caution: Italy and India photos are easy to tell apart by colour alone (AUC 0.98), so this gain may not carry over to new Indian people.
- Honestly: the gain is small (within noise for 93 people), and the best of 7 tries is slightly optimistic.

**A better balance is possible.** Same new model, cut-off chosen fairly for a lower target: aim 80% → finds 80%, clears 44% of healthy people; **aim 70% → finds 67%, clears 60%** (close to your 70/50 example; the old model gave 70/53). The app still aims at 90% as you asked earlier; switching is one number (`TARGET_SENS` in `eval/anemia_india.py`).

**New: photo upload.** `python -m app.screener --photo eye.jpg` uses a phone photo for the eyelid step (webcam still works; `--only eyelid --photo` needs no camera). Phone close-ups are closer to the training photos than webcam images. Full-size dataset photos run through this path: 30/30 accepted.

**Next:** correct the colours using the eye white before scoring (M3) so more phone photos can be used, then check against real blood tests.

## Part C — conjunctiva segmentation (547 images, 2 annotators)

Annotators agree only moderately with each other (Dice 0.73). Our a* threshold reaches 0.43 / 0.53 against them on those close-ups (it spills onto pink lid skin), but 0.78 against the whole inner-eyelid outline on Eyes-defy India. Table: `results/seg_check.md`.

## Open items
- Commit e42126e still has a Claude co-author line; removing it needs a one-time force-push (your call).
