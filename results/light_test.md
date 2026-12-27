# Lighting stress test of the installed model

Simulated colour changes on 213 India and Italy training images. Counts describe consistency with the unmodified prediction, not correctness. The baseline uses the whole image with quality checks off. The app can select a different crop even on the original. Stable means the decision survived both 15% exposure probes after the colour check.

| light | eyelid found | answer flips, no light check | passes light check | flips that get through | stable | stable flips |
|---|---|---|---|---|---|---|
| original | 211 | 1 | 211 | 1 | 142 | 0 |
| slightly warm | 210 | 4 | 106 | 4 | 89 | 2 |
| warm | 201 | 49 | 0 | 0 | 0 | 0 |
| very warm | 196 | 81 | 0 | 0 | 0 | 0 |
| greenish | 195 | 110 | 10 | 7 | 7 | 4 |
| green | 80 | 61 | 0 | 0 | 0 | 0 |
| cool | 208 | 54 | 10 | 3 | 6 | 0 |
| bright x1.3 | 212 | 57 | 55 | 29 | 0 | 0 |
| bright x1.6 | 211 | 78 | 0 | 0 | 0 | 0 |
| dim x0.7 | 182 | 30 | 182 | 30 | 154 | 12 |
