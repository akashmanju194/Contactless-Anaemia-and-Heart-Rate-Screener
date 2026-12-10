# Contactless anemia + vitals screener

Software-only, live-demoable screening prototype. **Not a medical device.**

| Track | Status |
|---|---|
| `tracks/heart_rate/`: heart rate from face video (rPPG, POS) | Milestone 1 |
| `tracks/hemoglobin/`: Hb estimate from lower-eyelid colour, sclera as white reference | Not started |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/get_model.sh          # MediaPipe face_landmarker.task (~3.7 MB) -> models/
```

## Run

```bash
python -m app.live_hr           # live view
python -m app.live_hr --log     # + CSV in eval/logs/ (or press "l" while running)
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
webcam frame ─► FaceLandmarker (468 pts) ─► forehead, left cheek, right cheek polygons
            ─► skin filter ─► mean R,G,B per region, and all regions together
last 10 s, for each of the 4 ─► resample to 30 Hz ─► POS ─► detrend ─► band-pass 0.7-3 Hz
            ─► Hann + FFT ─► peak = heart rate;  peak power / other power = SNR
pick the candidate with the highest SNR ─► show it if SNR >= threshold
```

- **Skin filter** (`roi.py`): keeps pixels whose chroma (Cr/Cb) looks like skin, dropping
  hair, brows and glasses. Of those, it drops the darkest and brightest 10% (shadows and glare).
  Turn it off with `--no-skin-filter` to compare.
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
app/live_hr.py                  live demo + CSV logging
tracks/heart_rate/pipeline.py   frame -> ROIs -> estimate; shared by live app and dataset runs
tracks/heart_rate/roi.py        landmarks -> ROIs -> skin-filtered mean RGB
tracks/heart_rate/pos.py        POS algorithm
tracks/heart_rate/spectral.py   resample, band-pass, FFT peak, SNR
tracks/heart_rate/estimator.py  sliding 10 s window, best-SNR region
eval/datasets/                  dataset loaders (common Recording interface); ubfc.py
eval/run_dataset.py             score the pipeline on a dataset
eval/compare.py                 app log vs oximeter readings
scripts/download_ubfc.py        fetch UBFC-rPPG DATASET_2 from Google Drive
tests/                          synthetic-signal and loader tests
```
