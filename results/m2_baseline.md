# M2 baseline — anemia from conjunctiva colour (Ghana dataset)

- Data: 514 distinct photos (291 anemic, 223 non-anemic) out of 4262 files; the rest are rotated/flipped copies or the same crop under another name (found by pixel fingerprint, not by file name). The dataset page reports 710 originals; only 514 distinct photos are in the download. Children aged 5 and under, 10 hospitals in Ghana.
- Patient groups: 454 from file numbers, merged to 425 by putting images with near-identical colour features (distance < 0.15) together — likely repeat photos of one eye. No patient IDs exist in the download, so this is a best guess, erring on the strict side.
- Labels only: the page says Hb, age and sex were recorded, but no such file is in the download, so no MAE in g/dL. The Hb cut-off behind the labels is not stated (WHO for under-5s is Hb < 11 g/dL).
- 5-fold CV split by these groups, repeated 5× with different shuffles: mean ± SD. Anemic = positive class. Threshold 0.5, nothing tuned.

| protocol | model | features | sensitivity % | specificity % | accuracy % | balanced acc % | AUC |
|---|---|---|---|---|---|---|---|
| grouped 5-fold, strict groups | majority class (always 'anemic') | none | 100.0 ± 0.0 | 0.0 ± 0.0 | 56.6 ± 0.0 | 50.0 ± 0.0 | 0.50 ± 0.00 |
| grouped 5-fold, strict groups | logistic regression | colour (26) | 78.8 ± 0.5 | 39.7 ± 1.8 | 61.9 ± 0.5 | 59.3 ± 0.7 | 0.67 ± 0.01 |
| grouped 5-fold, strict groups | random forest | colour (26) | 80.2 ± 1.3 | 67.9 ± 3.5 | 74.9 ± 1.8 | 74.0 ± 2.0 | 0.80 ± 0.01 |
| grouped by file number only (no near-dup merge) | random forest | colour (26) | 83.3 ± 1.2 | 72.9 ± 1.0 | 78.8 ± 0.9 | 78.1 ± 0.9 | 0.85 ± 0.01 |
| grouped 5-fold, strict groups | random forest | image size only (shortcut check) | 60.3 ± 2.6 | 39.4 ± 1.2 | 51.2 ± 1.7 | 49.9 ± 1.5 | 0.50 ± 0.02 |
| WRONG: random 5-fold, all files incl. augmented | random forest | colour (26) | 99.9 ± 0.0 | 99.9 ± 0.0 | 99.9 ± 0.0 | 99.9 ± 0.0 | 1.00 ± 0.00 |

Most informative features (random forest importance) and their means, anemic vs non-anemic:

- a_p10: importance 0.069; anemic 18.57 vs non-anemic 21.15
- a_mean: importance 0.054; anemic 23.89 vs non-anemic 27.18
- a_median: importance 0.053; anemic 23.92 vs non-anemic 27.42
- a_p90: importance 0.051; anemic 29.27 vs non-anemic 32.84
- G_p10: importance 0.044; anemic 98.37 vs non-anemic 94.75
- b_mean: importance 0.044; anemic 16.44 vs non-anemic 18.00

ImageHB sample (26 children, Hb 8.1–14.3 g/dL): has Hb, but eye photos are uncropped (no conjunctiva masks in the sample), so it needs segmentation first (M3). Too small for training; mean-prediction baseline MAE (leave-one-out) = 1.08 g/dL is the bar to beat.
