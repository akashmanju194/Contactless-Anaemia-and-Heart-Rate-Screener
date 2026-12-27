# Showing it live

## The day before, in the room you will use

- Double-click **Start Screener.command** and do both checks yourself. This is the one test nothing can replace.
- Sit with the window or lamp **in front of you**, not behind. Avoid direct sun on the face.
- Take two or three phone photos of the pulled-down eyelid: daylight, no flash, some eye white in view. Copy them to the desktop. HEIC files work.
- Run `.venv/bin/python -m tests` and `.venv/bin/python -m eval.rehearse`.

## Walkthrough, about three minutes

1. **Eyelid.** Click it on the first screen. Do it live, or press **Choose a photo** and select all your phone photos at once. Show the line around the red part, then the answer.
2. **Heart rate.** Press Back, then Heart rate, then Start. If you have a finger oximeter, compare.

## If something goes wrong

| What happens | What to do |
|---|---|
| Heart rate says "Not done yet" | Follow the advice, then **Continue**. Nothing collected is lost |
| Camera doesn't open | System Settings, Privacy & Security, Camera, allow Terminal. Close Zoom, FaceTime and similar apps. **Use another camera** if a phone was picked up |
| The eyelid isn't found | Draw a box around the red part, or use a phone photo |
| No camera at all | Eyelid: use the phone photos. Heart rate: start with `.venv/bin/python -m app --recording`, which adds a recorded study video. Say that it is a recording |

Don't show study photos where that isn't allowed.

## Say these limits before you are asked

- It is a reason to get a blood test, not an answer. It misses about 11 in 100 people with anemia and calls about 38 in 100 healthy people pale.
- Those numbers are from the study's camera. Laptop cameras wash out colour, which makes eyelids look paler.
- It has not been compared with an oximeter or a blood test on this laptop.
- Skin tones aren't labelled in the heart-rate data, so equal performance across skin tones is not shown.

## Sources

Recorded video: MCD-rPPG, Egorov et al. 2025, CC BY 4.0. Eyelid outlines: Rahman et al. 2023, Mendeley Data, CC BY 4.0. Anemia study photos: Eyes-defy-anemia, Dimauro et al. Children: ImageHB sample.
