# Contactless anemia + vitals screener

Software-only, live-demoable screening prototype. **Not a medical device.
This is a screening tool, not a diagnosis.**

| Track | Status |
|---|---|
| `tracks/heart_rate/`: heart rate from face video (rPPG, POS) | M1 done and frozen |
| `tracks/hemoglobin/`: anemia risk from inner-eyelid colour | Working first version (weak, see STATUS.md) |
| `app/screener.py`: one complete screening (heart rate → eyelid → result) | Offline rehearsal passed. Live validation pending |

## Quick start: the complete screening app

**Already set up on this Mac?** Double-click **Start Screener.command**. Press **O** on the consent screen to open a JPG or PNG without activating the camera. Press **O** again from a photo preview or result to choose another file. **Space** on the welcome screen starts the selected session. **Q** exits.

For a new installation, obtain the permitted Eyes-defy-anemia India and Italy folders with the original spreadsheets under `data/eyes_defy/` first. The Git repository excludes research data and model weights. From the project directory in Terminal, use a compatible Python 3.10+ installation (tested locally with 3.14).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && ./scripts/get_model.sh
python -m eval.anemia_india
```

Installation downloads packages and the face model. Training is local. Heart-rate-only mode works without Eyes-defy or the anemia model. The installed screener runs offline.

Run the screening:

```bash
python -m app.screener
```

1. **Heart rate (30 s).** Face the camera in steady, even light and keep still. Press **SPACE**.
   If the reading is unclear the app says **"Please retry"** instead of guessing (SPACE = retry, S = skip).
2. **Eyelid photo.** Gently pull down your lower eyelid, look up, and bring your eye close so the red
   inner eyelid fills the white box. Press **SPACE**. If the photo is too dark or blurry the app says
   **"Please retake"**. Check that the green line surrounds the red inner eyelid, then SPACE to use it
   (R = retake).
3. **Result screen.** Review heart rate and the experimental eyelid classification. A lower signal cannot exclude anemia.
   R = new screening, Q = quit.

Just one step: `python -m app.screener --only hr` or `--only eyelid`.

**Using a phone photo instead of the webcam (usually much better).** Take a close-up photo of the
pulled-down lower eyelid with a phone, in good light, so the red inner eyelid and some of the eye
white fill most of the picture. Copy it to the computer as JPG or PNG (iPhone: export HEIC as JPG). Then:

```bash
python -m app.screener --photo eye.jpg                 # heart rate on the webcam, eyelid from the photo
python -m app.screener --only eyelid --photo eye.jpg   # just check the photo; no camera needed
```

In step 2, press SPACE to check the photo (C = use the webcam instead). The photo file is only read, never copied.

- The photo can show half the face; the app looks for the eyelid itself. If it can't find it, **drag a box around
  the red inner eyelid with the mouse**. If the green line is in the wrong place, press **B** to draw a box.
- **Use daylight or a white light, no flash, and keep some eye white in view.** If the light is yellow or green, or
  the eyelid is overexposed, the app asks for a retake and gives no anemia result, because the colours are too
  different from the photos the model learned from. It judges the light by the colour of the eye white.
No photo or video is saved to disk.
The first time, macOS asks for camera permission for Terminal: allow it, then run the app again.

Press **L** at the outline preview to simulate lamp changes and **L** again to return. Run `python -m app.screener --stability` to withhold classifications that change under a simulated ±15% brightness shift or lack complete probe features. This optional check rejects many photos and cannot guarantee correctness.

Run all camera-free tests with `python -m tests`. See [demo instructions](DEMO.md) and [validation slide](validation.html).

| Evidence | Result | Limitation |
|---|---|---|
| [MCD heart rate](results/screening_hr.md) | 96.9% within 5 BPM among displayed readings, 61.8% shown | No skin-tone labels |
| [Eyes-defy India](results/anemia_india.md) | 88.6% sensitivity, 33.3% specificity | Person-level cross-validation on 93 people |
| [Hb intervals](results/robustness.md) | Ridge mean width 7.02 g/dL | Too broad for personal reporting |
| [Light stress](results/light_test.md) | 29 of 55 accepted decisions changed at 1.3x brightness | Synthetic changes to training photos |

## Heart-rate-only live view (setup as above)

```bash
python -m app.live_hr           # live view
python -m app.live_hr --log     # + CSV in eval/logs/ (or press "l" while running)
python -m app.live_hr --profile legacy   # the settings used before M1 tuning
python -m tests.test_pipeline   # synthetic checks, no camera needed
```

On macOS, run it from Terminal.app (not an embedded shell) so it can ask for camera permission.

Keys (click the video window first): `q` quit · `l` start/stop logging ·
digits + `Enter` save a pulse-oximeter reading · `Backspace` / `Esc` fix / cancel the entry.

## Validating against a pulse oximeter

1. Run with `--log`. Wear the oximeter on your resting hand and sit still.
2. Every ~20 s, type the oximeter's BPM into the video window and press Enter.
   It is logged as a `reference` row next to the app's current estimate, so you don't
   need to write down any times.
3. `python -m eval.compare eval/logs/hr_<…>.csv` lists every reading and reports MAE / RMSE /
   bias / % within 5 BPM / r, for all estimates and for the ones that passed the quality gate.
   (Readings written down by hand: `python -m eval.compare <log> oximeter.csv` with `time,bpm` rows.)

Note: the app's estimate covers the **last 10 s**, and oximeters also average over several seconds,
so expect some lag when the heart rate is changing.

## How the heart-rate pipeline works

```
webcam frame ─► FaceLandmarker (468 pts) ─► forehead, left cheek, right cheek, whole-face oval
            ─► mean R,G,B per region, plus the 3 small regions together ("all")
last 10 s, for each of the 5 ─► resample to 30 Hz ─► POS ─► detrend ─► band-pass 0.7-3 Hz
            ─► Hann + FFT ─► peak = heart rate;  peak power / other power = SNR
pick the candidate with the highest SNR ─► show it if SNR >= 3.5 dB
                                           AND another region agrees within 5 BPM
```

**Settings profiles** (`tracks/heart_rate/profiles.py`). `tuned` is the default. It was chosen
from 384 settings on half the MCD-rPPG patients and checked once on the other half
(`results/hr_tuning.md`). `legacy` is the pre-tuning setup: skin filter on, no face oval,
no agreement gate. Use `--profile legacy` to switch back.

- **Whole-face oval:** about 10× more pixels than a cheek, so less camera noise. It competes as an
  extra candidate and is drawn only when it wins.
- **Agreement gate:** a strong peak in one region can be a flicker or a head-movement rhythm.
  If no other region finds a rate within 5 BPM, the app says "Hold still" instead of a number.
- **Skin filter** (`roi.py`, off in `tuned`): keeps pixels whose chroma (Cr/Cb) looks like skin,
  then drops the darkest and brightest 10%. On the tune half, turning it off scored slightly
  better (useful 59.0% → 61.5% on its own), and the best setting overall had it off. Why is not tested.
- **Best region:** lighting is rarely even across a face. Averaging a shadowed cheek
  with a well-lit one dilutes the pulse, so each region is scored separately and the best one wins.
  The chosen region is drawn with a thicker outline, and every region's SNR is logged.
- **Camera lock:** after 2 s the app tries to switch off auto exposure and white balance,
  because their adjustments land in the heart-rate band. The terminal says whether it worked.
  On macOS, OpenCV often can't change these, so steady lighting matters.

- **Why average whole regions?** The pulse changes skin colour by roughly 0.1-0.5%,
  far below per-pixel camera noise. Averaging thousands of pixels cancels the noise
  (it is random) but keeps the pulse (it is the same everywhere).
- **POS** (`pos.py`) separates the pulse from brightness changes. See the docstring for the 3 steps.
- **Band-pass 0.7-3.0 Hz** = 42-180 BPM. It removes slow lighting drift and fast flicker.
- **Resolution:** a 10 s window gives 0.1 Hz = **6 BPM** true resolution. Zero-padding the FFT
  makes the peak position smoother but does not add information. Longer windows give finer
  resolution but respond more slowly.
- **SNR gate:** below `--snr-threshold` (3.5 dB by default) the app shows *"Hold still / improve lighting"*.
  Known limit: above ~105 BPM (e.g. after exercise) the pulse is often too weak in the face colour
  and the app can show a wrong, too-low number (see `STATUS.md`).
  Taking the best of 4 candidates gives noise more chances to look good. On synthetic pure noise,
  the best-of-4 SNR passes 3 dB ~7% of the time and 3.5 dB ~3%, hence 3.5. Tune it with your own logs.

Tips for a good demo: steady, even, front-facing light (a window or desk lamp, no flicker); sit
~50 cm from the camera; stay still. Webcam auto-exposure and auto-white-balance shifts can inject artefacts.

## Benchmark datasets

Datasets live in `data/` (gitignored: their licences forbid redistribution).

```bash
pip install -r requirements-dev.txt                 # adds gdown
python scripts/download_ubfc.py --list              # UBFC-rPPG DATASET_2 subjects
python scripts/download_ubfc.py --first 5           # -> data/ubfc/subjectN/{vid.avi, ground_truth.txt}
python -m eval.run_dataset ubfc                     # score every downloaded subject
```

Google Drive often refuses downloads with "Too many users have viewed or downloaded this file". If that happens,
wait a few hours and re-run (finished files are skipped), or download in a browser while signed in to Google
and use the same folder layout.

`eval.run_dataset` pushes each video through the same `HeartRatePipeline` as the live app. Each estimate
(covering the last 10 s) is compared with the mean oximeter HR over that same window. Summary tables go to
`results/`, and per-estimate logs go to `eval/logs/` (local only).

## Layout

```
app/screener.py                 complete screening: heart rate -> eyelid photo -> result
app/live_hr.py                  heart-rate live view + CSV logging (for oximeter checks)
tracks/hemoglobin/eyelid.py     find the inner eyelid + photo quality (dark / blurry)
tracks/hemoglobin/model.py      anemia risk: logistic regression on eyelid colour
eval/anemia_india.py            train (India + Italy) + person-level cross-validation on India
eval/light_test.py              re-light dataset photos: does the light check stop wrong answers?
eval/anemia_experiments.py      compare feature versions + ROC curve (results/anemia_roc.png)
tracks/heart_rate/pipeline.py   frame -> ROIs -> estimate; shared by live app and dataset runs
tracks/heart_rate/profiles.py   named settings: tuned (default), legacy
tracks/heart_rate/roi.py        landmarks -> ROIs -> mean RGB (optional skin filter, face oval)
tracks/heart_rate/pos.py        POS algorithm (chrom.py: CHROM, optional, lost in tuning)
tracks/heart_rate/spectral.py   resample, band-pass, FFT peak, SNR
tracks/heart_rate/estimator.py  sliding 10 s window, best-SNR region, agreement gate
tracks/heart_rate/measurement.py 30 s measurement -> one BPM + confidence
eval/datasets/                  dataset loaders (common Recording interface); ubfc.py
eval/run_dataset.py             score the pipeline on a dataset (--profile)
eval/trace_cache.py, replay.py  record face colours once, replay settings fast (tuning)
eval/tune_hr.py                 tune on the tune half, report once on the test half
eval/compare.py                 app log vs oximeter readings
scripts/download_ubfc.py        fetch UBFC-rPPG DATASET_2 from Google Drive
tests/                          synthetic-signal and loader tests
```
