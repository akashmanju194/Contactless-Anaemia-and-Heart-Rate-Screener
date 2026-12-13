# Anemia model — Eyes-defy India, cross-validated by person

93 people, 66 anemic (WHO cut-offs by age and sex), one photo each. 5-fold cross-validation by person, repeated 10 times; mean (lowest–highest repeat). Cut-off chosen inside each training part to catch ~90% of anemic people. Model: logistic regression. Italy photos (120 people) are only ever added to the training part; all numbers are on India people. Features: RG_mean, RG_median, a_mean, a_median, a_p10, a_p90, b_mean, a_top5_median, RG_top5_median, a_minus_sclera, b_minus_sclera, RG_over_sclera, a_white_balanced. Comparison of versions: results/anemia_experiments.md.

| inner-eyelid pixels from | finds anemic people (sensitivity) | says healthy people are fine (specificity) | % of everyone flagged | AUC |
|---|---|---|---|---|
| auto, 13 features, trained on India + Italy (the app) | 88.6% (86–91) | 33.3% (30–41) | 82% | 0.68 (0.68–0.69) |
| auto, 7 features, India only (previous app model) | 90.3% (86–94) | 21.1% (19–22) | 87% | 0.65 (0.62–0.68) |
| expert outline, 7 features, India only (upper bound) | 89.5% (86–94) | 32.6% (26–41) | 83% | 0.69 (0.66–0.72) |
| flag everyone (baseline) | 100% | 0% | 100% | 0.50 |

Auto region vs the expert outline (Dice, median): palpebral 0.37, palpebral + forniceal 0.78.

Caveats: (1) small data (93 people) — expect a few % to change with new data. (2) Photos were taken with a phone macro attachment and its own LED; the webcam sees a smaller, differently lit eyelid, so these numbers are an upper bound for the app until it is checked against blood tests. (3) India is no longer an untouched test set; there is no independent Indian test set now. (4) The 13-feature version was picked as the best of 7 versions on these same people, so its numbers are slightly optimistic; its AUC gain over the previous model is within noise. (5) Italy photos differ from India photos as a batch (a model tells them apart with AUC 0.98), so Italy may help or hurt on new Indian data.
