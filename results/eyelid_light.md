# Eyelid check in different light

93 Indian participants (66 anemic). Simulated light changes on study photos; people the models never saw (5-fold cross-validation by person, 3 shuffles). There is no independent Indian test set.

**Before**: no answer when the photo's light is unlike the study's. **Now**: such photos are corrected using the eye white and judged by a second model trained on corrected photos.

| light | answered before | answered now | finds anemic, now | clears healthy, now | answer differs from study light, now | (if the check were simply switched off) |
|---|---:|---:|---:|---:|---:|---:|
| as photographed (study lamp) | 100% | 100% | 90% | 32% | 0% | 0% |
| daylight, slightly cool | 22% | 100% | 91% | 26% | 12% | 6% |
| daylight, cool | 0% | 100% | 94% | 23% | 13% | 11% |
| warm room lamp | 81% | 100% | 78% | 41% | 16% | 13% |
| very warm lamp | 0% | 63% | 84% | 18% | 14% | 64% |
| greenish tube light | 16% | 99% | 91% | 16% | 16% | 17% |
| half the light | 92% | 92% | 93% | 23% | 5% | 5% |
| 40% more light | 96% | 99% | 58% | 64% | 32% | 32% |
| flatter camera contrast | 99% | 99% | 96% | 17% | 9% | 9% |
| harder camera contrast | 94% | 100% | 70% | 53% | 21% | 19% |
| weaker camera colour | 100% | 100% | 100% | 11% | 13% | 13% |
| stronger camera colour | 92% | 100% | 57% | 72% | 35% | 34% |
| laptop webcam (imitated) | 74% | 99% | 100% | 5% | 15% | 15% |

The light-corrected model on its own (study light): finds 89.1%, clears 19.6%, AUC 0.64. That is weaker than the main model (88.6%, 33.3%, 0.68), so the app says when it was used.

The correction undoes the colour and brightness of the light. It cannot undo a camera's own contrast and colour processing: washed-out colour (weaker colour, webcam rows) looks like a pale eyelid, so nearly everyone is flagged. A phone close-up is a fairer test than a laptop webcam.
