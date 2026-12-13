# Anemia screener — project instructions for Claude Code

You own the build of this project from here on. Read this file at the start of every session.

## Goal
A software-only, live-demoable screener that runs on a laptop webcam (later a phone):
1. **Heart rate** from face video (rPPG, POS algorithm). Its job is to build trust: judges compare it live against a pulse oximeter.
2. **Hemoglobin estimate** from lower-eyelid (conjunctiva) colour, corrected for lighting using the white of the eye (sclera) as an in-frame reference. **This is the core contribution.**
3. **Triage result:** "looks fine" or "refer for a blood test". This is a screening aid, never a diagnosis.

The target users are in India, so the system must work on medium and dark skin tones, not just light ones.

## The user
- A student learning the field. Explain each step briefly in plain words.
- Wants you to drive the build. Make sensible decisions yourself; stop and ask only at the checkpoints below.

## Repository
- Remote: https://github.com/akashmanju194/Contactless-Anaemia-and-Heart-Rate-Screener.git
- The local folder is `anemia-screener/`. If it has no remote yet, add this one as `origin`. Default branch: `main`.
- If the remote already has commits (e.g. a README or licence created on GitHub), pull and merge them first. Never force-push.
- Commit after every working step with a clear message, and push at the end of each session. Never leave a session with uncommitted working code.

## Never commit
- Datasets (`data/`): their licences forbid redistribution.
- Model files (`models/`): they're downloaded by `scripts/get_model.sh`.
- Any video or image of a real person, including the user's own sessions.
- Large files (over 5 MB), `.venv/`, and secrets or tokens.
- Session logs and recordings stay local in `eval/logs/` and `eval/recordings/` (gitignored). Small anonymised result tables (`results/*.csv`, `results/*.md`) may be committed.

Check `.gitignore` covers all of the above before the first push.

## Working rules
- **Dependencies:** pin exact versions in requirements.txt. Ask before adding any package not already listed, and before any download.
- **Live defaults:** don't change the live app's default settings until you've shown the user a results table that justifies the change.
- **Honest numbers:** report every result as measured, including bad ones. Tune on one part of the data and report on a part you didn't tune on.
- **Status file:** after each milestone, update STATUS.md with what's done, the key numbers, open problems and the next step. Keep it under one page; the user pastes it into another chat for review.

## Things only the user can do (ask, then wait)
- Request and download datasets that need an account, a form or a licence.
- Grant macOS camera permission and run live sessions in Terminal.app.
- Run oximeter sessions and type readings into the app. **The user has no oximeter at the moment.**
- Approve downloads, new dependencies and anything pushed to GitHub for the first time.

## Current status (start of handoff)
- Milestone 1 (heart rate) works end to end: roi.py, pos.py, spectral.py, estimator.py, live_hr.py, compare.py, test_pipeline.py.
- Best live session: a BPM was shown 18% of the time; gated readings were off by 6.4 BPM on average (n = 8, one session, oximeter readings noted by hand and unreliable). Treat this as untested, not as a measured accuracy.
- Known problems: a false rhythm around 50–54 BPM (mostly from the left cheek) passes the gate; the 10 s window limits resolution to ~6 BPM; readings jump between seconds; exposure can't be locked on this Mac.
- **Nothing is committed yet. Commit and push first.**

## Roadmap

### M1 — finish heart rate (oximeter testing is on hold; use public datasets)
1. **Commit and push** the current state.
2. **Video-file input:** the pipeline must run on recorded videos as well as the live webcam, using the same code path.
3. **Benchmark datasets** (the user requests access and puts them in `data/`):
   - `data/ubfc/` — UBFC-rPPG DATASET_2: 42 subjects, webcam, uncompressed, CMS50E oximeter ground truth (`vid.avi` + `ground_truth.txt`; line 1 PPG, line 2 HR, line 3 time). Mostly lighter skin (Fitzpatrick 2–3).
   - `data/mmpd/` — MMPD: 33 subjects, Fitzpatrick 3–6, phone camera, four lighting conditions and four activities.
   - `data/ucla/` — UCLA-rPPG if access is granted: ~100 subjects, Fitzpatrick 1–6, uncompressed.
   Write one loader per dataset with a common interface (frames, timestamps, ground-truth HR, subject ID, skin-tone label where available).
4. **Evaluation:** mean absolute error, % within 5 BPM, and coverage (% of time a number is shown), per video, overall, and **per skin-tone group**. Split by subject: tune on half, report on the other half.
5. **Tune** on the tuning half:
   - window length 10 / 15 / 20 s
   - **consensus gate instead of best-SNR:** accept only when at least 2 regions agree within 5 BPM. Picking the highest SNR out of 4 candidates lets noise win by chance, which is likely why the false 50 BPM rhythm passes.
   - limit on BPM change per second
   - median of passing readings over the last 5 s
   - for darker skin: check whether the skin filter or the brightness clipping removes too many pixels, and whether exposure is driving pixels into saturation
6. **Measurement mode:** a guided 30 s measurement that returns one BPM plus a confidence level, instead of a flickering live number. This is the mode used in the demo.
7. **Guidance and robustness:** face-position box, too-dark / backlit warning, pause on head movement, reset on face loss.
8. **Raw-signal recording** for live sessions: per-frame, per-region skin-filtered mean R, G, B, pixel count and a head-motion measure (no video). A replay script runs any recording through the pipeline with chosen settings.
9. **Later, when the user has an oximeter again:** ≥3 live sessions of ~5 min each, with ~30 s of exercise in the middle, readings typed into the app. Report these separately from the datasets.

**Exit criteria:** on the held-out dataset subjects, in measurement mode, at least 80% of results within 5 BPM; report the medium/dark skin group separately and flag any gap. Live oximeter confirmation follows when possible.
**Checkpoint:** show the results table (overall and per skin tone) and the proposed defaults, wait for approval, then freeze M1.
**Timebox:** don't let M1 run past ~3 working sessions after the datasets arrive. If the criteria aren't met by then, report where it stands and move on to M2.

### M2 — hemoglobin baseline (offline, no camera)
**The system must work on Indian people. Indian data is the main training and test data; other datasets are secondary.**
- **Primary: SEWA Rural anemia dataset** (Hugging Face `sewa-rural-care/anemia-survey-dataset`, `data/sewa/`). ~5,870 participants from rural Gujarat; conjunctiva, tongue and fingernail photos on Samsung phones with camera metadata; Hb from venous CBC (plus HemoCue); age, sex, pregnancy status. Gated: the user requests access and creates a Hugging Face token. Licence CC BY-NC 4.0 plus SEWA's data-use policy: **never redistribute raw files, never commit or upload them anywhere.** The full set is ~650 GB, mostly fingertip-video frames: download only what's needed (see below).
- **Indian external test set: Eyes-defy-anemia** (`data/eyes_defy/`; the user downloads it, e.g. from the Kaggle mirror `harshwardhanfartale/eyes-defy-anemia`). 95 Indian + 123 Italian full-eye photos with sclera, hand-segmented conjunctiva and lab Hb. Cite the original authors (Dimauro et al.). **Changed 2026-12-13 by the user:** the India folder is now training data, validated by 5-fold cross-validation split by patient. There is no independent Indian test set any more, so every India number is a cross-validation estimate; say so whenever you report one. The Italy folder may be used as extra training data, but evaluate on India only.
- **Secondary:** Ghana conjunctiva dataset (Mendeley `nt7r8hv2pz`, `data/ghana_conjunctiva/`; use original images only, never augmented copies) and the ImageHB sample (Panjab University, Indian children). Use for extra training or comparison, reported separately.
- **Efficient SEWA download:** first inspect the Parquet schema. Read only the columns needed (participant ID, conjunctiva image, camera metadata, Hb values, age, sex, pregnancy status) using column projection (e.g. pyarrow or DuckDB over HTTP with the user's token), so the fingertip-video frames are never downloaded. Start with ~50 shards (~400 participants), check the data, then scale up. Store locally in `data/sewa/`.
- A loader per dataset returning image, conjunctiva mask or crop, Hb, patient ID.
- **Splits:** SEWA split by participant into train / validation / test (e.g. 70/15/15), stratified by Hb category and sex. Report on SEWA test and Eyes-defy India (cross-validated) separately. Pregnant participants reported as their own group.
- Features: mean and percentiles of R, G, B, R/G ratio, CIELAB a*.
- Models: linear regression and random forest. Small data → no deep learning yet.
- Evaluation: 5-fold cross-validation **split by patient**; mean absolute error in g/dL; sensitivity and specificity for anemia (WHO: Hb < 11 g/dL for children 6–59 months, < 12 for non-pregnant women, < 13 for men). Also train on one dataset and test on another.
- Report sensitivity prominently: the data is imbalanced, so plain accuracy misleads.

**Checkpoint:** show the results table before M3.

### M3 — lighting correction that works on Indian eyes (the core idea)
**Required reading first:** Wemyss et al., PLOS ONE 2023 (sclera-based white balancing worked in Ghanaian children) and Wemyss et al., 2025 (the same approach largely failed in 486 pregnant women in India, likely because scleral pigmentation is more common there). Our contribution is fixing that failure, not repeating the method.
- Use SEWA (if conjunctiva photos include the sclera) and Eyes-defy (full-eye photos).
- Segment the sclera (start classical: thresholding plus eye landmarks; go learned only if needed).
- **Pigmentation check:** measure whether the sclera is usable as a white reference (yellowing, brown patches, redness, too small). Report how often it fails on Indian eyes.
- When the sclera is usable: correct the colour so it's neutral, then re-extract eyelid features.
- **When it isn't:** fall back to another reference. Candidates: camera metadata (SEWA logs Camera2 settings), and screen-light ambient subtraction for live capture (one photo with the screen dark, one with it bright white; the difference cancels room light). Test whether screen light is strong enough at 20–30 cm.
- Compare on Indian test sets: no correction vs sclera-only vs sclera + pigmentation check + fallback.
- **Lighting stress test:** re-tint images to imitate warm, cool and dim lamps. Show that raw-feature predictions drift while corrected ones stay stable. This result is the headline of the project.
- Reject the photo when the sclera looks abnormal (yellow or red) or is too small.

**Checkpoint:** show the stress-test table and before/after images.

### M4 — live capture
- Webcam photo of the pulled-down lower eyelid with the sclera visible.
- Find the eye with MediaPipe landmarks, segment the conjunctiva and sclera, apply M3, output an Hb range.
- On-screen guidance: framing, focus, lighting; reject blurry or badly lit photos.

### M5 — integrated app
- One flow: measurement-mode heart rate → eyelid photo → triage screen.
- The triage screen shows the Hb range (not a single number), heart rate, a confidence note, and "refer for blood test" when indicated.
- Runs fully offline. Stores no images. Shows a consent note.

### M6 — demo readiness
- A demo script: (1) heart rate vs oximeter, (2) the lamp test live, (3) a validation slide with M1/M2/M3 numbers, including the per-skin-tone results.
- A README with setup in 3 commands, results tables and limitations.
- A rehearsal checklist: lighting setup, fallback recordings if the live camera fails.

## Out of scope
Don't build or claim blood pressure or blood-oxygen (SpO2) estimates from the camera.
