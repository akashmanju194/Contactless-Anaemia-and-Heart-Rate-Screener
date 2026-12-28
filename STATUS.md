# Contactless screener, 27 December 2026

The screener is now a local app with its own interface. Open **Start Screener.command**. The old OpenCV windows are gone.

## Why it failed in good light, and what changed

| Problem | Cause | Now |
|---|---|---|
| Heart rate: 30 s, then "Please retry" | Each second was judged alone and 40% had to be strong. In four December sessions on this webcam 4 to 18% were | Evidence adds up over the recording. Stops when sure, can continue past 60 s. Correct at webcam-like noise: 72% of attempts (old rule 26%), [held-out patients](results/hr_accumulate.md) |
| Eyelid: daylight photos refused | The light check only accepted light like the study lamp (0% of simulated cool daylight) | Light is corrected using the eye white, with its own model: 100% answered, [cross-validated](results/eyelid_light.md) |
| "Use another camera" never reached the iPhone | The app read the list of cameras once. A phone that joined later stayed invisible | The list stays current and the button names the other camera. Not yet tried with the real phone |
| Eyelid: not found | A colour rule found 23% of eyelids in half-face photos | Small learned finder: 100% close up, 84% far away, [test photos](results/eyelid_finder.md) |

## Evidence

- **Heart rate:** 29 held-out recordings, 116 attempts. A number in 86%, 94% of those within 5 BPM, mean error 3.2 BPM. "High" readings 98% right, "approximate" ones 64% (11 cases). Weak above 105 BPM.
- **Anemia:** 93 people in India, cross-validation by person, no independent Indian test set. Sensitivity 88.6%, specificity 33.3%, AUC 0.68. Light-corrected route: 89.1%, 19.6%, 0.64.
- **Hemoglobin number:** still withheld, range about 7 g/dL wide.
- 44 automatic tests pass. The full flow was run in a browser with a recorded face and with a simulated webcam.

## Not done yet

- **No test on the real webcam.** Only the user can do this (macOS camera permission). Noise and light results are simulations.
- No oximeter or blood-test comparison. No skin-tone labels.
- Laptop cameras wash out colour, so the eyelid check flags nearly everyone on webcam pictures. A phone photo is fairer.
