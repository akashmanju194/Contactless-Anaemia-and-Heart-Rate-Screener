# Contactless screener · 27 December 2026

The integrated offline prototype is ready for rehearsal. Open **Start Screener.command**. Press Space to consent and use the camera or O for a local photo only. O also changes photos, B adjusts the outline, L simulates lighting at the preview, R restarts from the result and Q quits. No images or results are saved by the integrated app. Separate live logging is opt-in.

## Evidence

- [Heart rate](results/screening_hr.md) — 29 MCD recordings from held-out patients, 157 eligible attempts. The screener displayed 61.8%. Of displayed readings, 96.9% were within 5 BPM and mean absolute error was 1.7 BPM. Across all attempts 59.9% were within 5 BPM. Few high-rate recordings, unreliable above 105 BPM. No skin-tone labels.
- [Anemia](results/anemia_india.md) — 93 Indian participants, 66 anemic. Repeated person-level cross-validation, with Italy added only to training. Sensitivity 88.6%, specificity 33.3%, AUC 0.68, 82% flagged. Model selection reused these participants. No independent Indian test set. No diagnosis or reassurance from the lower classification.
- [Hemoglobin](results/robustness.md) — India-only five-fold cross-validation. Ridge and random forest each had 1.38 g/dL mean absolute error. Mean interval widths were 7.02 and 7.19 g/dL. The app withholds numerical Hb.
- [Lighting](results/light_test.md) — simulation on 213 training images. Optional `--stability` reduced changed dim-light decisions from 30/182 to 12/154 accepted, but accepted only 142/213 originals and no 1.3x brightened images. Default settings unchanged. Manual outlines still require human verification.
- [Rehearsal](DEMO.md) — camera-free checks and a recorded UBFC input with an unrelated study photo. No claim of live performance.

## Remaining evidence

Run the integrated flow with consent and concurrent oximeter readings. Validate against independent paired phone photos and lab Hb, including varied devices, lighting and documented skin tones. Characterize unusable sclera references and evaluate alternative illumination before enabling any fallback. No reliable automated anatomical verification or pigmentation-specific validation yet.
