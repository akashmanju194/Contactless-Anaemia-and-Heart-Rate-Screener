# Three-minute rehearsal

## Before opening the camera

- From the project directory, run `.venv/bin/python -m tests`. Keep the local model files installed.
- Run `.venv/bin/python -m eval.rehearse` to check the full calculation offline. This needs a local UBFC recording and the Eyes-defy India subject 1 JPG. The two inputs belong to different people. Never present them as a single participant.
- Use indirect daylight, a steady camera and a consenting volunteer. Close screen sharing before choosing personal photos. Avoid projecting study photos unless permitted. Use the aggregate slide below if consent or a camera is unavailable.
- Keep a pulse oximeter nearby if available. Have a permitted local JPG or PNG ready for camera failure. Keep session logs off for public demos.

## Walkthrough

1. Open **Start Screener.command**. Explain the local processing and limitations. The volunteer can decline with Q. Space accepts and opens the camera.
2. Start the 30-second measurement. Explain that the software tracks small changes in reflected colour. Compare the result with readings taken during the same interval. An unclear result is a retry. Count those attempts too. Press S to skip.
3. Use the guide box or press O for a file. Confirm that the outline surrounds the actual inner lower eyelid. B permits manual correction. Reject other red objects, shadows and incorrect outlines. The app cannot verify anatomy reliably.
4. Press L on the preview. The app simulates warm and dim light on the same crop. It repeats automatic segmentation using standard checks, even if a manual box or the optional stability check was used. Discuss any change or rejection. Press L to return. Space confirms only the original. Repeat the real capture under a different room lamp if practical. A changed result demonstrates a limitation.
5. Show the research disclaimer, then Q to exit. R starts a new consent step. Use the offline [validation slide](validation.html) for the evidence. A single demo does not measure accuracy.

## Reproduction

- `python -m eval.screening_hr` uses local MCD test data and cached traces. If caches are missing, first run `python -m eval.trace_cache --datasets mcd_rppg --workers 1`. Optional documented labels belong in `data/mcd_rppg/skin_tone.csv` with columns `patient_id,skin_tone`. Leave unknown labels empty.
- `python -m eval.robustness` evaluates hemoglobin regression and simulated lighting on Indian participants by cross-validation. It uses India-only models to compare features.
- `python -m eval.light_test` tests the installed India + Italy model on development photos. Simulated brightness changes cannot validate real camera, pigmentation or lamp performance.
- For a future consented webcam comparison, use `python -m app.live_hr --log --trace` for three five-minute sessions. Type concurrent oximeter values and press Enter. Press Q to finish and use the printed replay ID with `python -m eval.live_trace ID --window 15 --skin`. Traces are sensitive local measurements. They store RGB means, counts, timestamps and forehead movement, without video. Replay uses the tuned agreement rule. Sampling and resets may differ from the live view.
