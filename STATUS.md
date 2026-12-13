# STATUS — contactless anemia + vitals screener

Updated 2026-12-13. Full tables in `results/`; datasets in `data/README_local.md` (local only). **M1 (heart rate) is frozen. The complete screening app works end to end (`python -m app.screener`) but has not yet been tried on a live camera.**

## The complete app (2026-12-13)

`python -m app.screener`: 30 s heart rate → eyelid photo → one result screen (heart rate, anemia risk, "Looks fine" / "Please get a blood test", "This is a screening tool, not a diagnosis."). No photo or video is saved (a test checks this).

| check (no live camera) | result |
|---|---|
| whole app, driven by a recorded face video + a dataset eye photo | ran start to finish; 72 BPM (true 72.1); eyelid scored; result screen shown |
| heart rate, "Please retry" unless confidence is high/medium, test half (29 MCD) | numbers shown 62% of the time, **97% of them within 5 BPM** (was 85% when every number was shown); above 105 BPM a wrong number now appears in 6% of attempts (was 44%) |
| eyelid "Please retake", 95 India photos shrunk to webcam size | too dark: 95/95 rejected; strongly blurred: 95/95 rejected; slightly blurred: 9/95 rejected; sharp: 0/95 rejected |

Weak spot: the app can't tell an eyelid from other red areas by itself (lips, some backgrounds), so it shows a green outline and asks the user to confirm.

## Track 1 — heart rate: M1 frozen (2026-12-12)

**Live default = `tuned` profile:** POS, 10 s window, skin filter off, whole-face oval as an extra region, and an agreement gate (another region within 5 BPM). `python -m app.live_hr --profile legacy` gives the old settings.

**Data.** 30 MCD-rPPG patients (webcam; one rest and one post-exercise video each), split by patient: 15 to tune, 15 to test. UBFC (1 subject) is test only.

| test half (29 MCD recordings) | ≤5 BPM of shown % | shown % | meas MAE |
|---|---|---|---|
| legacy (old defaults) | 75.6 | 75.8 | 9.6 |
| **tuned (live default)** | **85.1** | 77.1 | 6.8 |
| tuned + "Please retry" unless high/medium confidence (screener app) | **96.9** | 61.8 | 1.7 |

The M1 target (≥ 80%) is met on held-out patients. ≤ 90 BPM: 97.5%. 90–105: 72.7%. **> 105: 0%**: the pulse is too weak in the face colour, and there are only 3 test recordings. The app now says "Please retry" there almost every time. A PPG reference bug (each beat counted twice in parts of 6 recordings) was found and fixed; re-tuning picked the same setting. Details: `results/hr_tuning.md`.

**Next:** a live test with the oximeter (you), and more fast-heart-rate videos.

## Track 2 — anemia from eyelid colour (2026-12-13)

**Your decision (2026-12-13):** train on Eyes-defy India and stop waiting for SEWA. India is no longer an untouched test set. The test is 5-fold cross-validation by person, repeated 10 times, so no one is tested by a model that saw them. The cut-off is set inside each training part to catch ~90% of anemic people.

| India, 93 people (66 anemic) | finds anemic people | says healthy people are fine | AUC |
|---|---|---|---|
| **app model** (automatic eyelid region) | **90%** (86–94) | **21%** (19–22) | 0.65 |
| same, with experts' hand-drawn outline | 90% (86–94) | 33% (26–41) | 0.69 |
| flag everyone | 100% | 0% | 0.50 |

**What this means.** The model rarely misses an anemic person, as you asked. But it tells only about 1 in 5 healthy people they're fine, so in practice it flags almost everyone (87%). Eyelid colour alone is a weak signal in this data. The automatic eyelid region matches the experts' outline of the whole inner eyelid well (Dice 0.78). The photos came from a phone with a magnifier and its own light, so webcam results are untested and probably worse. Earlier models trained elsewhere were near chance on India (Ghana → India AUC 0.59).

**Next:** check the app against real blood tests. Then try a white-of-eye colour reference (M3) and more training data (SEWA).

## Part C — conjunctiva segmentation (547 images, 2 annotators)

| comparison | Dice mean | Dice median | % images Dice ≥ 0.8 |
|---|---|---|---|
| annotator 1 vs annotator 2 | 0.73 | 0.74 | 22 |
| a* Otsu threshold vs annotator 1 / 2 | 0.43 / 0.53 | 0.40 / 0.52 | 7 / 12 |
| whole eyelid box vs annotator 1 | 0.17 | 0.16 | 0 |

The annotators disagree (annotator 2's region is ~1.6× larger). On these close-up images the threshold spills onto pink lid skin. On Eyes-defy India photos the same method (now `tracks/hemoglobin/eyelid.py`) matches the whole inner-eyelid outline better (Dice 0.78).

## Open items
- Commit e42126e still has a Claude co-author line; removing it needs a one-time force-push (your call).
