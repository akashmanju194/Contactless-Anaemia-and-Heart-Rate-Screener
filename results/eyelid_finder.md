# Finding the inner eyelid in half-face photos

138 test photos (phone, half a face, eyelid pulled down by hand), taken after the 383 training photos. **Found** = the box is centred on the hand-drawn eyelid and of similar width. The same person may appear in both parts; the dataset does not say who is who.

| view | old colour rule: found | learned finder: found | learned finder: box in the wrong place |
|---|---:|---:|---:|
| close (eyelid as photographed) | 23% | 100% | 0% |
| further away (half size) | 20% | 99% | 1% |
| far (one third) | 20% | 84% | 13% |

False alarms on 290 ordinary face pictures with no eyelid pulled down (MCD test patients): old rule 40%, learned finder 3%. The app also checks sharpness, brightness and redness before using a box, and the person confirms the outline.
