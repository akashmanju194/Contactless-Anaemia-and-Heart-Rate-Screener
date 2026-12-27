# Contactless screener, 27 December 2026 (evening)

The user tested seven phone photos of their own eyelid. The app refused six, even when the eyelid was marked by hand. Heart rate worked well and its calculation is unchanged.

## What was wrong, and what changed

| Problem | Cause | Now |
|---|---|---|
| "Too bright" | Our own colour conversion cut off strong iPhone reds: 91% of one eyelid looked overexposed, really 9% | Conversion fixed |
| "Too yellow", "too coloured", "blurry", also after marking by hand | Refusal rules for light and focus | Removed. Light is corrected instead, and blur barely matters: AUC 0.70 sharp, 0.69 clearly blurred |
| Eyelid found badly in close-ups | The finder was only trained on wider photos | Retrained at all distances, and it now draws the outline too: [97 to 100% found](results/eyelid_finder.md) |
| Nearly every phone photo flagged (105 of 108 public ones) | Second colour model for unusual light | One number for any light, [tested on three groups](results/anemia_india.md) |
| Heart rate had to be done first | One fixed order of steps | First screen with two separate buttons |
| Too much text and detail | | One instruction at a time, no charts |

All seven photos now get an answer, but not the same one: five pale, two not pale. Together the app says "Not sure".

## Evidence

- **Eyelid colour, 93 adults in India, cross-validated:** AUC 0.70 (was 0.68, within chance). With anemia: 69% pale, 20% not sure, 11% missed. Without: 38% pale, 39% not sure, 23% not pale. The old model flagged 67% of healthy people and missed 11%.
- **Not used for the cut-offs:** Italy AUC 0.89; 26 Indian children on ordinary phone photos AUC 0.72.
- **Simulated light and blur:** always an answer, no flips between pale and not pale, but 1 to 34% move to or from "not sure". Washed-out or vivid cameras change about half the answers.
- **Heart rate:** unchanged, [81% of attempts correct](results/hr_accumulate.md) on held-out patients.

## Not done yet

- The cut-offs belong to the study camera. On the children's photos everyone counted as pale. Fixing that needs phone photos **with blood test results**, even 30 to 50 people. This is now the main limit on accuracy.
- Live eyelid check on the real webcam, oximeter comparison, skin-tone labels.
