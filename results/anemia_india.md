# Eyelid colour check

One number per photo: how red the inner eyelid is, partly corrected with the eye white. Anemia is by the WHO cut-offs. AUC: how well the number ranks people, 0.5 is a coin toss and 1 is perfect, with a 95% range.

## Does the number separate people?

| people | anemic | AUC | used for |
|---|---:|---:|---|
| India, 93 adults, study camera with a lamp | 66 | 0.70 (0.58 to 0.82) | setting the cut-offs |
| Italy, 120 adults, same camera | 23 | 0.89 (0.82 to 0.95) | testing only |
| India, 26 children, ordinary phone photos of both eyes | 13 | 0.72 (0.50 to 0.91) | testing only |

The model this replaces scored 0.68 on the Indian adults in the study's own light and 0.64 in any other light. With 93 people the difference is within chance; what clearly changed is that every photo gets an answer, and other light rarely moves the ranking.

## What the app says (Indian adults, cut-offs set on other people)

| | pale | not sure | not pale |
|---|---:|---:|---:|
| people with anemia | 69% | 20% | 11% |
| people without | 38% | 39% | 23% |

## Same photos, other light and cameras (simulated)

| change | gets an answer | AUC | same answer as before | flips between pale and not pale |
|---|---:|---:|---:|---:|
| as photographed | 100% | 0.70 | 100% | 0% |
| cool daylight | 100% | 0.71 | 75% | 0% |
| warm room lamp | 100% | 0.70 | 85% | 0% |
| very warm lamp | 100% | 0.69 | 66% | 0% |
| greenish tube light | 100% | 0.69 | 77% | 0% |
| half the light | 100% | 0.70 | 99% | 0% |
| slightly blurred | 100% | 0.69 | 90% | 0% |
| clearly blurred | 100% | 0.69 | 77% | 0% |
| washed-out camera | 100% | 0.70 | 61% | 5% |
| vivid camera | 100% | 0.70 | 46% | 4% |

## How much of the eye white's tint to subtract

| share | India, adults | Italy | India, children |
|---|---:|---:|---:|
| 0% | 0.74 | 0.92 | 0.66 |
| 25% | 0.73 | 0.91 | 0.68 |
| 50% (used) | 0.70 | 0.89 | 0.72 |
| 75% | 0.67 | 0.86 | 0.74 |
| 100% | 0.64 | 0.83 | 0.76 |

## Limits

- Half was chosen after seeing this last table, so the children are a check but not a completely blind one.
- The cut-offs belong to cameras that show colour like the study's. A washed-out camera makes everyone look paler: with these cut-offs 100% of the children's photos count as pale, although half the children are healthy.
- Small groups. No blood test has been compared with this app on an ordinary phone or laptop.
