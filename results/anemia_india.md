# Anemia model — Eyes-defy India, cross-validated by person

93 people, 66 anemic (WHO cut-offs by age and sex), one photo each. 5-fold cross-validation by person, repeated 10 times; mean (lowest–highest repeat). Cut-off chosen inside each training part to catch ~90% of anemic people. Model: logistic regression on 7 colour-ratio features (RG_mean, RG_median, a_mean, a_median, a_p10, a_p90, b_mean).

| inner-eyelid pixels from | finds anemic people (sensitivity) | says healthy people are fine (specificity) | % of everyone flagged | AUC |
|---|---|---|---|---|
| auto (as the app does) | 90.3% (86–94) | 21.1% (19–22) | 87% | 0.65 (0.62–0.68) |
| expert outline (upper bound) | 89.5% (86–94) | 32.6% (26–41) | 83% | 0.69 (0.66–0.72) |
| flag everyone (baseline) | 100% | 0% | 100% | 0.50 |

Auto region vs the expert outline (Dice, median): palpebral 0.37, palpebral + forniceal 0.78.

Caveats: (1) small data (93 people) — expect a few % to change with new data. (2) Photos were taken with a phone macro attachment and its own LED; the webcam sees a smaller, differently lit eyelid, so these numbers are an upper bound for the app until it is checked against blood tests. (3) India is no longer an untouched test set; there is no independent Indian test set now.
