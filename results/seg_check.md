# Part C — conjunctiva segmentation check

Eye Conjunctiva Segmentation Dataset (Rahman et al. 2023, CC BY 4.0): 547 images, 2 annotators. Method fixed in advance, nothing tuned: a* (redness) Otsu threshold inside a box around the eyelid (annotated region padded 25% per side), open/close, largest blob, fill holes; scored at 0.25× resolution.

| comparison | Dice mean | Dice median | Dice p10 | Dice min | % images Dice ≥ 0.8 | IoU mean | IoU median |
|---|---|---|---|---|---|---|---|
| annotator 1 vs annotator 2 (full res) | 0.733 | 0.742 | 0.629 | 0.389 | 22.3 | 0.586 | 0.590 |
| threshold method vs annotator 1 | 0.434 | 0.397 | 0.178 | 0.082 | 7.3 | 0.306 | 0.248 |
| threshold method vs annotator 2 | 0.532 | 0.516 | 0.277 | 0.145 | 11.7 | 0.391 | 0.348 |
| baseline: whole eyelid box vs annotator 1 | 0.166 | 0.163 | 0.118 | 0.069 | 0.0 | 0.091 | 0.089 |

**Why the annotators differ:** the disagreement is systematic, not noise. A median 98.1% of annotator 1's region lies inside annotator 2's, but annotator 2 marks 1.57× the area (median; > 1 in 99% of images): annotator 2 draws a wider boundary. A containment measure (like the dataset page's ~99.9% 'intersection') hides this; Dice does not. Conjunctiva covers a median 0.74% of each photo.

Predicted / annotated area: median 3.93 (< 1 = method finds too little; > 1 = it spills onto skin/sclera). Too small (< 0.5) in 0% of images, too big (> 1.5) in 87%.

Worst 5 (Dice vs annotator 1): 261.png (0.08, area ratio 23.39), 209.png (0.11, area ratio 11.36), 415.png (0.11, area ratio 17.44), 251.png (0.11, area ratio 17.34), 414.png (0.11, area ratio 17.23)
