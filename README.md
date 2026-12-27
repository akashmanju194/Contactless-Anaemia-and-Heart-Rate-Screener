# Contactless anemia and heart-rate screener

Two checks with an ordinary camera: the colour of the inner lower eyelid (paleness can be a sign of anemia)
and heart rate from the face. **Not a medical device. A screening tool, not a diagnosis.**

| Part | What it does |
|---|---|
| `app/` | The app: a first screen with two buttons, and one screen per check |
| `tracks/hemoglobin/` | Finds and outlines the inner eyelid, and measures how red it is |
| `tracks/heart_rate/` | Heart rate from face video (rPPG, POS) |
| `eval/`, `results/` | How every number here was measured |

## Start it

**On this Mac:** double-click **Start Screener.command**. The first time, macOS asks whether Terminal may use the camera. Allow it, then start again.

It opens a window on this computer only (`127.0.0.1`). No picture, video or result is saved or sent anywhere.

- **Eyelid.** Pull the lower lid down, look up and come close. The photo is taken by itself. Or choose one or more phone photos (JPG, PNG or iPhone HEIC). If the line is in the wrong place, draw a box around the red part.
- **Heart rate.** Face a window and press Start. It takes 15 to 60 seconds.

The two checks don't depend on each other.

## New installation

Python 3.10 or newer (tested with 3.14). Datasets and model files are not in this repository, because their licences forbid it.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && ./scripts/get_model.sh   # packages and the face model
python -m eval.eyelid_finder     # eyelid finder; needs data/conjunctiva_seg, data/eyes_defy and data/mcd_rppg
python -m eval.anemia_india      # colour cut-offs; needs data/eyes_defy (and data/imagehb_sample for one extra test)
python -m app
```

Without the eyelid files, heart rate still works. `python -m app --recording` adds a button that measures heart rate from a recorded study video, for when there is no camera.

## How well it works

| Evidence | Result | Limit |
|---|---|---|
| [Finding the eyelid](results/eyelid_finder.md) | Found in 97 to 100% of phone photos, near or far | The same person may be in training and test photos |
| [Eyelid colour, 93 adults in India](results/anemia_india.md) | Of people with anemia: 69% pale, 20% not sure, 11% missed. Of people without: 38% called pale | Cross-validation, study camera |
| [Eyelid colour, 26 children in India](results/anemia_india.md) | Ranks them with AUC 0.72 (0.5 is chance) | Very small. The cut-offs don't suit that camera: all were called pale |
| [Heart rate, held-out patients](results/hr_accumulate.md) | A number in 86% of attempts, 94% of those within 5 BPM. With webcam-like noise: 73% and 98% | Noise is simulated. Least reliable above 105 BPM. No skin-tone labels |
| [Hemoglobin estimate](results/robustness.md) | Range about 7 g/dL wide, so the app doesn't show one | |

Checks: `python -m tests` (no camera needed) and `python -m eval.rehearse` (recorded inputs through the whole calculation). See [DEMO.md](DEMO.md).

## How the eyelid check works

1. A small neural network looks at the picture, picks the likeliest spots, zooms in and outlines the inner eyelid (`finder.py`).
2. Hemoglobin swallows green light, so the check measures red against green inside the outline.
3. The eye white shows the colour of the lamp. Half of its tint is subtracted (`pallor.py`): all of it would be right if every eye white were the same, but many are slightly yellow or brown.
4. Two cut-offs give three answers: pale, not sure, not pale. With several photos the middle one counts, and photos that contradict each other give "not sure".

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

## How the app's heart rate works

Skin colour changes very slightly with every heartbeat. For each 8-second stretch of video the app asks "which rate stands out?" On a laptop webcam that answer is often wrong, but wrong answers are scattered and right ones keep landing in the same place. So it adds all the stretches together and reads the rate where they pile up (`tracks/heart_rate/accumulate.py`). The older rule needed each stretch to be convincing alone.

## How the live view's pipeline works (developer tool)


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
app/__main__.py                 starts the screener (python -m app)
app/engine.py, camera.py        the two checks, live guidance and the camera
app/checks.py                   eyelid picture -> number
app/server.py, app/ui/          local-only web server and the interface
app/live_hr.py                  heart-rate live view + CSV logging (for oximeter checks)
tracks/hemoglobin/finder.py     find and outline the inner eyelid
tracks/hemoglobin/eyelid.py     read photos (heic.py: iPhone files), frame the eyelid, refuse what can't be measured
tracks/hemoglobin/pallor.py     how red it is, and the three answers
eval/eyelid_finder.py           train and test the finder
eval/anemia_india.py            set the cut-offs, cross-validate, test on Italy and on Indian children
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
