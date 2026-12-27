# Eyes-defy India development checks

Five-fold cross-validation on 93 people, one photo each. No independent test set.
Reduced-size photos from the study camera. Results do not establish phone or webcam accuracy.

## Hemoglobin regression (g/dL)

Each training fold reserves 20 people for split conformal calibration at nominal 90% coverage.
Width is the full interval from lower to upper bound. All methods use the same splits.

| Model | Mean absolute error | Mean width | Coverage |
|---|---:|---:|---:|
| Training median | 1.73 | 7.40 | 91.4% |
| Ridge | 1.38 | 7.02 | 95.7% |
| Random forest | 1.38 | 7.19 | 91.4% |

## Sensitivity to simulated lighting

India-only classifiers use identical splits with thresholds chosen inside training folds.
Raw uses 7 features. Extended adds both sclera and reddest-pixel features.
Flips compare each classifier to its own original decision on the same photo.
The last columns apply the existing app colour limits, developed using these photos.
These are stability checks, not estimates of diagnostic accuracy or of pigmentation.

| Light | Usable crops | Raw flips | Extended flips | Extended accepted | Accepted flips |
|---|---:|---:|---:|---:|---:|
| original | 93 | 0 | 0 | 93 | 0 |
| slightly warm | 92 | 7 | 11 | 65 | 7 |
| warm | 89 | 11 | 13 | 0 | 0 |
| very warm | 85 | 8 | 18 | 0 | 0 |
| greenish | 91 | 12 | 14 | 0 | 0 |
| green | 36 | 11 | 13 | 0 | 0 |
| cool | 93 | 8 | 10 | 1 | 1 |
| bright x1.3 | 93 | 12 | 35 | 47 | 20 |
| bright x1.6 | 93 | 19 | 50 | 0 | 0 |
| dim x0.7 | 82 | 10 | 22 | 82 | 22 |
