# Anemia model — improvement attempts (2026-12-13, timeboxed to 1 hour)

Eyes-defy India: 93 people (66 anemic). 5-fold cross-validation by person, repeated 10 times; AUC is the mean (lowest–highest repeat). With 93 people, AUC differences below ~0.05 are within noise. Every version is tested on India people only; Italy is only ever added to the training part. Several versions were compared on the same people, so the best one's numbers are a little optimistic. ROC curves: `results/anemia_roc.png`.

## 1. All versions (AUC: 0.5 = coin toss, 1.0 = perfect)

| features | trained on | AUC | sens / spec at cut-off for 90% sens | spec at 70% sens (read off curve) | sens at 50% spec (read off curve) |
|---|---|---|---|---|---|
| base | India | 0.65 (0.62–0.68) | 90% / 21% | 55% | 73% |
| base + top5 | India | 0.64 (0.61–0.66) | 90% / 21% | 51% | 70% |
| base + sclera | India | 0.67 (0.62–0.72) | 89% / 30% | 59% | 78% |
| base + top5 + sclera | India | 0.67 (0.62–0.70) | 91% / 31% | 55% | 74% |
| relative only (top5 + sclera) | India | 0.66 (0.59–0.70) | 91% / 26% | 51% | 70% |
| base | India + Italy | 0.62 (0.60–0.63) | 89% / 24% | 44% | 62% |
| base + top5 + sclera | India + Italy | 0.68 (0.68–0.69) | 89% / 33% | 51% | 71% |

Sclera found in 100% of India photos and 100% of Italy photos (missing values filled with the training median).

## 2. Other cut-offs, chosen fairly (inside each training part)

| model | aim: catch | finds anemic (sens) | says healthy are fine (spec) |
|---|---|---|---|
| current (base, India) | 90% | 90% | 21% |
| current (base, India) | 80% | 79% | 37% |
| current (base, India) | 70% | 70% | 53% |
| best (base + top5 + sclera, India + Italy) | 90% | 89% | 33% |
| best (base + top5 + sclera, India + Italy) | 80% | 80% | 44% |
| best (base + top5 + sclera, India + Italy) | 70% | 67% | 60% |

## 3. Italy batch check

A model can tell an Italy photo from an India photo by eyelid colour alone with AUC 0.98 (1.0 = always). Mean eyelid redness (a* median, healthy / anemic): India 30.2 / 27.3, Italy 28.5 / 21.4. Anemic: India 71%, Italy 19%.

**Winner by the pre-set rule (highest mean AUC): base + top5 + sclera, trained on India + Italy, AUC 0.68 (current model 0.65).**
