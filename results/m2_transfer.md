# M2 transfer — conjunctiva colour models on Eyes-defy-anemia (Italy, India)

Nothing tuned; all models fixed before India was loaded. India is a held-out test set (prediction only). Anemia truth = WHO cut-off on lab Hb (women < 12, men < 13 g/dL).

Italy: 120 usable subjects (23 anemic); skipped: Italy-15: palpebral mask unusable (region covers 100.0% of the image); Italy-93: no Hb value; Italy-95: no photo or palpebral mask.
India: 93 usable subjects (66 anemic); skipped: India-2: palpebral mask unusable (cut-out colours differ from the photo (mean 11939 levels)); India-7: no photo or palpebral mask.

## A. Trained on Ghana (children, labels only), tested on adults

| test on | model | n | anemic | sensitivity % | specificity % | % called anemic | AUC | Spearman(P, Hb) |
|---|---|---|---|---|---|---|---|---|
| Italy | always 'non-anemic' (baseline) | 120 | 23 | 0.0 | 100.0 | 0.0 |  |  |
| Italy | logistic regression | 120 | 23 | 82.6 | 90.7 | 23.3 | 0.91 | -0.51 |
| Italy | random forest | 120 | 23 | 73.9 | 30.9 | 70.0 | 0.58 | -0.22 |
| Italy #1-31 (early batch) | always 'non-anemic' (baseline) | 30 | 21 | 0.0 | 100.0 | 0.0 |  |  |
| Italy #1-31 (early batch) | logistic regression | 30 | 21 | 85.7 | 88.9 | 63.3 | 0.93 | -0.67 |
| Italy #1-31 (early batch) | random forest | 30 | 21 | 71.4 | 22.2 | 73.3 | 0.42 | 0.34 |
| Italy #32+ (later batch) | always 'non-anemic' (baseline) | 90 | 2 | 0.0 | 100.0 | 0.0 |  |  |
| Italy #32+ (later batch) | logistic regression | 90 | 2 | 50.0 | 90.9 | 10.0 | 0.77 | -0.25 |
| Italy #32+ (later batch) | random forest | 90 | 2 | 100.0 | 31.8 | 68.9 | 0.59 | -0.20 |
| India | always 'non-anemic' (baseline) | 93 | 66 | 0.0 | 100.0 | 0.0 |  |  |
| India | logistic regression | 93 | 66 | 27.3 | 77.8 | 25.8 | 0.59 | -0.37 |
| India | random forest | 93 | 66 | 24.2 | 77.8 | 23.7 | 0.54 | -0.08 |

**Italy confound:** subjects #1-31 are an earlier batch (different file naming and mask style) holding 21 of the 23 anemic patients; colour features alone separate the two batches with AUC 0.88. So Italy-wide numbers partly measure the batch, not only anemia. The per-batch rows above show the within-batch signal.

## B. Italy, 5-fold cross-validation by patient, repeated 5× (Hb regression)

| model | n | anemic | MAE g/dL | bias | sensitivity % | specificity % | Pearson r |
|---|---|---|---|---|---|---|---|
| mean Hb (baseline) | 120 | 23 | 1.62 ± 0.01 | -0.00 | 0.0 | 100.0 | -0.21 |
| linear regression | 120 | 23 | 1.40 ± 0.02 | -0.01 | 58.3 | 92.6 | 0.54 |
| random forest | 120 | 23 | 1.13 ± 0.02 | 0.08 | 64.3 | 92.8 | 0.69 |

## C. Trained on all Italy, tested on held-out India (Hb regression)

| model | n | anemic | MAE g/dL | bias | sensitivity % | specificity % | Pearson r |
|---|---|---|---|---|---|---|---|
| mean Hb (baseline) | 93 | 66 | 2.57 | 2.30 | 0.0 | 100.0 | -0.00 |
| linear regression | 93 | 66 | 2.09 | 1.37 | 48.5 | 77.8 | 0.51 |
| random forest | 93 | 66 | 1.71 | 0.33 | 65.2 | 44.4 | 0.45 |
