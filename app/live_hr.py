"""Live webcam heart rate (milestone 1).

Run from the project root:
    python -m app.live_hr                 # live view
    python -m app.live_hr --log           # also write eval/logs/hr_<time>.csv
    python -m app.live_hr --profile legacy   # the settings used before M1 tuning

Keys (click the video window first):
    q        quit
    l        start/stop logging
    0-9      type the pulse-oximeter BPM, Enter to save it in the log,
             Backspace to fix a digit, Esc to cancel the entry
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tracks.heart_rate import HREstimate
from tracks.heart_rate.pipeline import HeartRatePipeline
from tracks.heart_rate.profiles import DEFAULT_PROFILE, PROFILES, get_profile
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH

LOG_DIR = Path(__file__).resolve().parents[1] / "eval" / "logs"
GREEN, AMBER, RED, WHITE, CYAN = (80, 220, 80), (0, 180, 255), (60, 60, 230), (255, 255, 255), (230, 200, 60)
REGIONS = ("forehead", "left_cheek", "right_cheek", "face")  # "face" exists only if the profile uses it
KEY_ENTER = (13, 10)
KEY_BACKSPACE = (8, 127)
KEY_ESC = 27


class CsvLogger:
    """One row per second ("estimate"), plus one row per oximeter entry ("reference").

    A reference row repeats the newest app estimate, so each oximeter reading
    sits next to the estimate it should be compared with; no clock matching needed.
    """

    FIELDS = (["timestamp", "unix_time", "event", "ref_bpm", "bpm", "raw_bpm", "snr_db",
               "reliable", "roi"] + [f"snr_{r}" for r in (*REGIONS, "all")] + ["skin_frac", "fps"])

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f = path.open("w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        self._w.writeheader()

    def write(self, est: HREstimate | None, fps: float, skin_frac: float | None,
              ref_bpm: int | None = None) -> None:
        now = time.time()
        row = {
            "timestamp": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
            "unix_time": f"{now:.3f}",
            "event": "reference" if ref_bpm is not None else "estimate",
            "ref_bpm": ref_bpm if ref_bpm is not None else "",
            "bpm": f"{est.bpm:.1f}" if est and est.reliable else "",
            "raw_bpm": f"{est.bpm:.1f}" if est else "",
            "snr_db": f"{est.snr_db:.2f}" if est else "",
            "reliable": int(bool(est and est.reliable)),
            "roi": est.roi if est else "",
            "skin_frac": f"{skin_frac:.2f}" if skin_frac is not None else "",
            "fps": f"{fps:.1f}",
        }
        for r in (*REGIONS, "all"):
            v = est.roi_snr.get(r) if est else None
            row[f"snr_{r}"] = f"{v:.2f}" if v is not None else ""
        self._w.writerow(row)
        self._f.flush()  # so the file is complete even if the app is killed

    def close(self) -> None:
        self._f.close()


def new_log_path() -> Path:
    return LOG_DIR / f"hr_{datetime.now():%Y%m%d_%H%M%S}.csv"


def try_lock_camera(cap: cv2.VideoCapture) -> None:
    """Freeze exposure and white balance, if the camera driver allows it.

    Auto-exposure and auto-white-balance keep nudging brightness and colour,
    and those nudges land in the same frequency band as a heartbeat. We let
    them settle first (caller waits), then try to switch them off. Support
    depends on the OS backend and camera; on macOS (AVFoundation) OpenCV
    often cannot change these, so we report what actually happened.
    """
    checks = [
        ("auto exposure", cv2.CAP_PROP_AUTO_EXPOSURE, (0.25, 0, 1)),  # values differ per backend
        ("auto white balance", cv2.CAP_PROP_AUTO_WB, (0,)),
    ]
    for label, prop, values in checks:
        before = cap.get(prop)
        accepted = any(cap.set(prop, v) for v in values)
        after = cap.get(prop)
        if accepted and after != before:
            print(f"[camera] {label}: locked ({before} -> {after})")
        else:
            print(f"[camera] {label}: can't be changed from OpenCV on this camera/OS "
                  "(keep the lighting steady instead)")


def draw_text(img, text, org, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_waveform(img, bvp: np.ndarray, color, height=80, margin=10):
    """Plot the filtered pulse signal along the bottom of the frame."""
    h, w = img.shape[:2]
    top = h - height - margin
    overlay = img.copy()
    cv2.rectangle(overlay, (margin, top), (w - margin, h - margin), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    y = bvp - bvp.mean()
    peak = np.max(np.abs(y)) or 1.0
    xs = np.linspace(margin, w - margin, len(y))
    ys = top + height / 2 - (y / peak) * (height / 2 - 4)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="face_landmarker.task path")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE,
                    help=f"named settings (default {DEFAULT_PROFILE}; 'legacy' = before M1 tuning)")
    ap.add_argument("--window", type=float, help="override the profile's analysis window, seconds")
    ap.add_argument("--snr-threshold", type=float, help="override the profile's min SNR (dB) to show a BPM")
    ap.add_argument("--trace", action="store_true", help="save local colour traces and movement for replay")
    ap.add_argument("--log", action="store_true", help="start with CSV logging on")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the preview")
    ap.add_argument("--no-skin-filter", action="store_true", help="average all pixels in each region")
    ap.add_argument("--no-camera-lock", action="store_true", help="leave auto exposure / WB on")
    args = ap.parse_args()
    trace = None
    if args.trace:
        from eval.live_trace import LiveTrace
        trace = LiveTrace()
    prof = get_profile(args.profile)
    prof = dataclasses.replace(prof, window_sec=args.window or prof.window_sec,
                               snr_threshold_db=prof.snr_threshold_db if args.snr_threshold is None
                               else args.snr_threshold,
                               skin_filter=prof.skin_filter and not args.no_skin_filter)
    print(f"[settings] profile {prof.name}: {prof.method.upper()}, window {prof.window_sec:g} s, "
          f"SNR gate {prof.snr_threshold_db:g} dB, skin filter {'on' if prof.skin_filter else 'off'}, "
          f"face region {'on' if prof.face_region else 'off'}, "
          f"agreement gate {f'{prof.agreement_bpm:g} BPM' if prof.agreement_bpm else 'off'}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. On macOS, allow camera "
                         "access for your terminal in System Settings > Privacy & Security.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    logger = CsvLogger(new_log_path()) if args.log else None
    if logger:
        print(f"Logging to {logger.path}")

    t0 = time.monotonic()
    camera_locked = args.no_camera_lock
    latest: HREstimate | None = None
    fps, frame_times = 0.0, []
    entry = ""                       # oximeter digits being typed
    last_ref: tuple[int, str] | None = None  # (bpm, clock time) of the last saved reading

    with HeartRatePipeline(args.model, profile=prof) as pipeline:
        estimator = pipeline.estimator
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame; stopping.")
                break
            t = time.monotonic() - t0
            if not camera_locked and t > 2.0:   # let auto-exposure settle, then lock
                try_lock_camera(cap)
                camera_locked = True
                pipeline.reset()                # drop samples taken while it was adjusting
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)      # mirror for a natural "selfie" view

            frame_times = [ft for ft in frame_times if t - ft < 1.0] + [t]
            fps = len(frame_times)

            res = pipeline.process(frame, t)   # same code path as offline video runs
            rois, latest = res.rois, res.latest
            if trace is not None:
                trace.add(frame, rois, t)
            if res.updated and logger:
                logger.write(latest, fps, rois.skin_fraction if rois else None)

            # ---------- drawing ----------
            colour = GREEN if (latest and latest.reliable) else AMBER
            if rois is not None:
                for name, poly in rois.polygons.items():
                    chosen = latest is not None and (latest.roi == name or
                                                     (latest.roi == "all" and name != "face"))
                    if name == "face" and not chosen:
                        continue                        # don't clutter the view with the oval
                    cv2.polylines(frame, [poly], True, colour, 3 if chosen else 1, cv2.LINE_AA)

            if rois is None:
                draw_text(frame, "No face detected", (20, 45), 1.0, RED)
            elif latest is None:
                pct = min(100, int(100 * estimator.buffered_sec / prof.window_sec))
                draw_text(frame, f"Measuring... {pct}%", (20, 45), 1.0)
            elif latest.reliable:
                draw_text(frame, f"{latest.bpm:.0f} BPM", (20, 50), 1.4, GREEN, 3)
            else:
                draw_text(frame, "Hold still / improve lighting", (20, 45), 0.9, AMBER)

            snr_txt = f"SNR {latest.snr_db:+.1f} dB ({latest.roi})" if latest else "SNR --"
            draw_text(frame, f"{snr_txt}  min {prof.snr_threshold_db:+.1f}  {fps:.0f} fps  [{prof.name}]",
                      (20, 85), 0.55)

            fw = frame.shape[1]
            draw_text(frame, datetime.now().strftime("%H:%M:%S"), (fw - 130, 70), 0.7)
            if logger:
                draw_text(frame, "REC", (fw - 70, 35), 0.8, RED)
            if entry:
                draw_text(frame, f"Oximeter: {entry}_  (Enter to save)", (20, 120), 0.7, CYAN)
            elif last_ref:
                draw_text(frame, f"Saved oximeter {last_ref[0]} at {last_ref[1]}", (20, 120), 0.55, CYAN)
            if latest is not None:
                draw_waveform(frame, latest.bvp, colour)

            cv2.imshow("rPPG heart rate", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if ord("0") <= key <= ord("9") and len(entry) < 3:
                entry += chr(key)
            elif key in KEY_BACKSPACE:
                entry = entry[:-1]
            elif key == KEY_ESC:
                entry = ""
            elif key in KEY_ENTER and entry:
                ref = int(entry)
                entry = ""
                if not 30 <= ref <= 220:
                    print(f"Ignored oximeter value {ref} (outside 30-220)")
                    continue
                if logger is None:
                    logger = CsvLogger(new_log_path())
                    print(f"Logging to {logger.path}")
                logger.write(latest, fps, rois.skin_fraction if rois else None, ref_bpm=ref)
                last_ref = (ref, datetime.now().strftime("%H:%M:%S"))
                app_txt = f"app {latest.bpm:.1f} (SNR {latest.snr_db:+.1f})" if latest else "app: no estimate"
                print(f"[{last_ref[1]}] oximeter {ref}  |  {app_txt}")
            elif key == ord("q"):
                break
            elif key == ord("l"):
                if logger:
                    logger.close()
                    print(f"Saved {logger.path}")
                    logger = None
                else:
                    logger = CsvLogger(new_log_path())
                    print(f"Logging to {logger.path}")

    if logger:
        logger.close()
        print(f"Saved {logger.path}")
    cap.release()
    cv2.destroyAllWindows()
    if trace is not None:
        trace.save()


if __name__ == "__main__":
    main()
