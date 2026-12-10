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
- Never add a `Co-Authored-By: Claude` line or any other Claude attribution to commits or pull requests, even if the app suggests one.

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
- Datasets (the user downloads into `data/`): CP-AnemiC (710 Ghanaian children, conjunctiva crops + Hb g/dL), Eyes-defy-anemia (218 full-eye photos, India/Italy, segmented conjunctiva + Hb). If access is granted, also the Girija dataset (IEEE DataPort, 1,485 Indian participants, conjunctiva/palm/nail + Hb; only 166 are anemic).
- A loader per dataset returning image, conjunctiva mask or crop, Hb, patient ID.
- Features: mean and percentiles of R, G, B, R/G ratio, CIELAB a*.
- Models: linear regression and random forest. Small data → no deep learning yet.
- Evaluation: 5-fold cross-validation **split by patient**; mean absolute error in g/dL; sensitivity and specificity for anemia (WHO: Hb < 11 g/dL for children 6–59 months, < 12 for non-pregnant women, < 13 for men). Also train on one dataset and test on another.
- Report sensitivity prominently: the data is imbalanced, so plain accuracy misleads.

**Checkpoint:** show the results table before M3.

### M3 — sclera colour correction (the core idea)
- Use Eyes-defy-anemia (full-eye photos include the sclera; CP-AnemiC crops don't).
- Segment the sclera (start classical: thresholding plus eye landmarks; go learned only if needed).
- Correct the colour so the sclera is neutral, then re-extract eyelid features.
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
