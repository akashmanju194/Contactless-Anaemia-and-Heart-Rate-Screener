"""One complete screening: heart rate (30 s) -> eyelid photo -> one result screen.

Run from the project root (on macOS, in Terminal.app so it can use the camera):
    python -m app.screener                 # full screening
    python -m app.screener --only eyelid   # just the eyelid check
    python -m app.screener --only hr       # just the heart-rate measurement
    python -m app.screener --photo eye.jpg # eyelid step uses a photo file (e.g. from a phone)
    python -m app.screener --only eyelid --photo eye.jpg   # check a photo file, no camera needed

Photo file: a close-up phone photo of the pulled-down lower eyelid (the red inner
eyelid and some eye white filling most of the picture) is usually much better than
a laptop webcam. JPG or PNG; iPhone HEIC photos must be exported as JPG first.

Keys (click the window first): SPACE = start / take photo / use photo,
R = retake / restart, B = draw a box around the inner eyelid, S = skip a step, Q = quit.

If the inner eyelid is not found automatically, the photo is shown so you can drag a box
around it with the mouse; only the inside of the box is then searched.

Privacy: no photo or video is ever written to disk. Frames stay in memory and
the eyelid photo is dropped as soon as the result is shown. A --photo file is
only read, never copied or changed.

This is a screening tool, not a diagnosis.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tracks.heart_rate.measurement import MEASUREMENT_SEC, Measurement, combine
from tracks.heart_rate.pipeline import HeartRatePipeline
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel, features

GREEN, AMBER, RED, WHITE, GREY = (80, 200, 80), (0, 170, 255), (60, 60, 230), (255, 255, 255), (170, 170, 170)
SHOW_CONFIDENCE = ("high", "medium")      # anything less -> "Please retry" instead of a number
BURST_FRAMES = 12                         # eyelid photo = sharpest of this many frames
GUIDE_BOX = (0.30, 0.25, 0.70, 0.75)      # x0, y0, x1, y1 as fractions of the frame
NOTE = "This is a screening tool, not a diagnosis."


# ---------------------------------------------------------------- heart rate
class HRMeasurer:
    """Feed frames for MEASUREMENT_SEC seconds; get one heart rate + confidence."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, profile=None):
        self.pipeline = HeartRatePipeline(model_path, profile=profile)
        self.t0: float | None = None
        self.bpms: list[float] = []
        self.ok: list[bool] = []
        self.face = True

    def close(self):
        self.pipeline.close()

    def add(self, frame: np.ndarray, t: float) -> float:
        """Returns progress 0..1."""
        if self.t0 is None:
            self.t0 = t
        res = self.pipeline.process(frame, t - self.t0)
        self.face = res.rois is not None
        if res.updated and res.latest is not None:
            self.bpms.append(res.latest.bpm)
            self.ok.append(res.latest.reliable)
        return min(1.0, (t - self.t0) / MEASUREMENT_SEC)

    def result(self) -> Measurement:
        return combine(self.bpms, self.ok)


def hr_text(m: Measurement | None) -> tuple[str, bool]:
    """(text to show, reliable?). Unreliable -> 'Please retry', never a doubtful number."""
    if m is None:
        return "skipped", False
    if m.bpm is None or m.confidence not in SHOW_CONFIDENCE:
        return "Please retry", False
    return f"{m.bpm:.0f} BPM", True


# ---------------------------------------------------------------- eyelid
@dataclass
class EyelidOutcome:
    ok: bool
    reason: str                      # why to retake (if not ok)
    probability: float | None = None
    at_risk: bool | None = None
    preview: np.ndarray | None = None   # photo with the found region outlined (memory only)
    source: np.ndarray | None = None    # full photo, kept only until used, for drawing a box (memory only)
    light: str = ""                     # if set: colours too unlike the training photos, so no score


def guide_box(shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0, x1, y1 = GUIDE_BOX
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def check_eyelid(crops: list[np.ndarray], model: AnemiaModel, box=None) -> EyelidOutcome:
    """Pick the sharpest crop, check quality, find the inner eyelid (inside `box` if given), estimate risk."""
    results = [eyelid.analyse(c, box=box) for c in crops]
    i = max(range(len(crops)), key=lambda k: results[k].sharpness)
    best, source = results[i], crops[i]
    if not best.ok:
        return EyelidOutcome(False, best.reason, source=source)
    x = features(best.image, best.mask)
    if x is None:
        return EyelidOutcome(False, eyelid.NOT_FOUND, source=source)
    light = model.colour_problem(x, best.image, best.mask)
    p = None if light else model.probability(x)
    prev = cv2.resize(best.image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = cv2.resize(best.mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(prev, cnts, -1, (0, 255, 0), 2)
    return EyelidOutcome(True, "", p, None if light else p >= model.threshold, prev, source, light)


def check_photo_file(path: str, model: AnemiaModel) -> EyelidOutcome:
    """Eyelid check on a photo file instead of the webcam (read only; nothing is saved)."""
    img = eyelid.read_photo(path)
    if img is None:
        return EyelidOutcome(False, "could not read the photo file - use JPG or PNG")
    return check_eyelid([img], model)


def retake_tip(light: str) -> str:
    """What to change, from the problem(s) named by AnemiaModel.colour_problem."""
    tips = ["in daylight" if "light" in light else "", "with the eye white in view" if "eye white" in light else "",
            "less bright" if "bright" in light else ""]
    return ", ".join(t for t in tips if t)


def advice(eye: EyelidOutcome | None) -> tuple[str, tuple]:
    if eye is None or not eye.ok:
        return "Eyelid check not done - please retake it", AMBER
    if eye.light:
        return f"Please retake {retake_tip(eye.light)}", AMBER
    return ("Please get a blood test", RED) if eye.at_risk else ("Looks fine", GREEN)


# ---------------------------------------------------------------- drawing
def text(img, s, org, scale=0.7, color=WHITE, thick=2, box=True):
    """Text on a dark box, so it stays readable over any camera image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if box:
        (w, h), base = cv2.getTextSize(s, font, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + base + 4), (20, 20, 20), -1)
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def result_screen(m: Measurement | None, eye: EyelidOutcome | None, cutoff: float) -> np.ndarray:
    img = np.full((520, 860, 3), 30, np.uint8)
    text(img, "Screening result", (30, 55), 1.1, WHITE, 2, box=False)
    hr_s, hr_ok = hr_text(m)
    text(img, "Heart rate:", (30, 120), 0.8, box=False)
    text(img, hr_s, (260, 120), 0.9, GREEN if hr_ok else AMBER, box=False)
    if hr_ok:
        text(img, f"(confidence {m.confidence})", (420, 120), 0.6, GREY, 1, box=False)
    text(img, "Anemia risk:", (30, 180), 0.8, box=False)
    if eye is not None and eye.ok and eye.light:
        text(img, "unclear", (260, 180), 0.9, AMBER, box=False)
        text(img, f"({eye.light})", (420, 180), 0.6, GREY, 1, box=False)
    elif eye is not None and eye.ok:
        text(img, "HIGHER" if eye.at_risk else "LOW", (260, 180), 0.9, RED if eye.at_risk else GREEN, box=False)
        text(img, f"(score {eye.probability:.2f}, cut-off {cutoff:.2f})", (420, 180), 0.6, GREY, 1, box=False)
    else:
        text(img, "not measured", (260, 180), 0.9, AMBER, box=False)
    adv, col = advice(eye)
    cv2.rectangle(img, (30, 225), (830, 300), col, 2)
    text(img, adv, (50, 275), 1.0, col, 2, box=False)
    text(img, NOTE, (30, 360), 0.75, WHITE, 2, box=False)
    text(img, "The anemia estimate comes from eyelid colour only; only a blood test can confirm anemia.",
         (30, 400), 0.5, GREY, 1, box=False)
    text(img, "R = new screening    Q = quit", (30, 480), 0.6, GREY, 1, box=False)
    return img


def fit(img, max_w=960, max_h=640) -> tuple[np.ndarray, float]:
    """Image scaled down to fit the screen, and the scale used."""
    f = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f


class BoxDrawer:
    """Mouse: press, drag, release = a box. `take()` returns it once, in the shown image's pixels."""

    def __init__(self):
        self.start = self.end = None
        self.done = False

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start, self.end, self.done = (x, y), (x, y), False
        elif event == cv2.EVENT_MOUSEMOVE and self.start and not self.done:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start and not self.done:
            self.end, self.done = (x, y), True

    def reset(self):
        self.start, self.end, self.done = None, None, False

    def take(self):
        if not self.done:
            return None
        (x0, y0), (x1, y1) = self.start, self.end
        self.reset()
        return min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)


# ---------------------------------------------------------------- live app
def try_lock_camera(cap):
    """Heart rate: freeze exposure/white balance if the camera allows (see app/live_hr.py)."""
    from app.live_hr import try_lock_camera as lock
    lock(cap)


def unlock_camera(cap):
    """Eyelid photo: the eye is much closer than the face was, so let auto exposure adjust again."""
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)


def run(args) -> None:
    model = AnemiaModel.load() if args.only != "hr" else None
    cutoff = model.threshold if model is not None else float("nan")
    photo_only = args.only == "eyelid" and args.photo
    cap = None if photo_only else cv2.VideoCapture(args.camera)
    if cap is not None and not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. On macOS, allow camera access for "
                         "Terminal in System Settings > Privacy & Security > Camera.")
    win = "Anemia + heart-rate screener"
    state = "eye_intro" if args.only == "eyelid" else "hr_intro"
    meas: Measurement | None = None
    eye: EyelidOutcome | None = None
    hr: HRMeasurer | None = None
    message, crops, t_start, locked = "", [], time.monotonic(), False
    source, drawer = None, BoxDrawer()   # photo being boxed by hand (memory only)
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, drawer.on_mouse)
    use_photo = bool(args.photo)         # eyelid step: photo file (True) or webcam (False)
    if cap is not None:
        set_res(cap, 640, 480)
        if state == "eye_intro":
            set_res(cap, 1280, 720)
    try:
        while True:
            if cap is None:
                ok, frame = True, np.full((720, 1280, 3), 30, np.uint8)
            else:
                ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame; stopping.")
                break
            t = time.monotonic()
            view = cv2.flip(frame, 1)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if state == "hr_intro":
                if t - t_start > 2.0 and not locked:
                    try_lock_camera(cap)                 # let auto exposure settle first
                    locked = True
                text(view, "Step 1 of 2: heart rate (30 s)", (20, 40), 0.8)
                text(view, "Face the camera in steady light and keep still.", (20, 75), 0.6)
                text(view, "Press SPACE to start.  S = skip", (20, 105), 0.6)
                if message:
                    text(view, message, (20, 140), 0.65, AMBER)
                if key == ord(" "):
                    hr, message, state = HRMeasurer(args.model), "", "hr"
                elif key == ord("s"):
                    meas, state = None, next_after_hr(args, cap)
            elif state == "hr":
                prog = hr.add(frame, t)
                h, w = view.shape[:2]
                cv2.rectangle(view, (20, h - 40), (20 + int((w - 40) * prog), h - 20), GREEN, -1)
                cv2.rectangle(view, (20, h - 40), (w - 20, h - 20), WHITE, 1)
                text(view, f"Measuring heart rate... {int(30 * (1 - prog))} s left. Keep still.", (20, 40), 0.7)
                if not hr.face:
                    text(view, "No face found - look at the camera", (20, 75), 0.7, RED)
                if prog >= 1.0:
                    meas = hr.result()
                    hr.close()
                    hr = None
                    shown, reliable = hr_text(meas)
                    if reliable:
                        state = next_after_hr(args, cap)
                    else:
                        message = "Heart rate unclear: Please retry (SPACE), or S to skip."
                        state = "hr_intro"
            elif state == "eye_intro" and use_photo:
                text(view, "Step 2 of 2: eyelid photo (from a file)", (20, 40), 0.8)
                text(view, f"Photo: {args.photo}", (20, 75), 0.6)
                text(view, "Press SPACE to check it." + ("" if cap is None else "  C = use the webcam instead.")
                     + "  S = skip", (20, 105), 0.6)
                if message:
                    text(view, message, (20, 140), 0.7, AMBER)
                if key == ord(" "):
                    out = check_photo_file(args.photo, model)
                    if out.ok:
                        eye, message, state = out, "", "eye_confirm"
                    elif out.reason == eyelid.NOT_FOUND:
                        source, message, state = out.source, "Inner eyelid not found automatically.", "eye_box"
                        drawer.reset()
                    else:
                        message = f"Please retake the photo ({out.reason})."
                elif key == ord("c") and cap is not None:
                    use_photo, message = False, ""
                elif key == ord("s"):
                    eye, state = None, "result"
            elif state == "eye_intro":
                x0, y0, x1, y1 = guide_box(frame.shape)
                vx0 = frame.shape[1] - x1                       # box position in the mirrored view
                cv2.rectangle(view, (vx0, y0), (vx0 + x1 - x0, y1), WHITE, 2)
                text(view, "Step 2 of 2: eyelid photo", (20, 40), 0.8)
                text(view, "Gently pull down your lower eyelid and look up.", (20, 75), 0.6)
                text(view, "Bring your eye close so the red inner eyelid fills the box. Press SPACE.", (20, 105), 0.6)
                if message:
                    text(view, message, (20, 140), 0.7, AMBER)
                if key == ord(" "):
                    crops, state = [], "eye_burst"
                elif key == ord("s"):
                    eye, state = None, "result"
            elif state == "eye_burst":
                x0, y0, x1, y1 = guide_box(frame.shape)
                crops.append(frame[y0:y1, x0:x1].copy())
                text(view, "Hold still...", (20, 40), 0.8)
                if len(crops) >= BURST_FRAMES:
                    out = check_eyelid(crops, model)
                    crops = []
                    if out.ok:
                        eye, message, state = out, "", "eye_confirm"
                    elif out.reason == eyelid.NOT_FOUND:
                        source, message, state = out.source, "Inner eyelid not found automatically.", "eye_box"
                        drawer.reset()
                    else:
                        message, state = f"Please retake ({out.reason}).", "eye_intro"
            elif state == "eye_box":
                view, f = fit(source)
                if drawer.start:
                    cv2.rectangle(view, drawer.start, drawer.end, GREEN, 2)
                text(view, "Drag a box around the red inner eyelid with the mouse.", (15, 30), 0.6)
                text(view, "R = retake, S = skip", (15, 60), 0.6)
                if message:
                    text(view, message, (15, 90), 0.6, AMBER)
                box = drawer.take()
                if key == ord("r"):
                    source, message, state = None, "", "eye_intro"
                elif key == ord("s"):
                    source, eye, message, state = None, None, "", "result"
                elif box is not None and min(box[2:]) < 8:
                    message = "Box too small - press, drag and release."
                elif box is not None:
                    out = check_eyelid([source], model, box=tuple(round(v / f) for v in box))
                    if out.ok:
                        eye, source, message, state = out, None, "", "eye_confirm"
                    else:
                        message = f"Nothing usable in that box ({out.reason}). Try again, or R = retake."
            elif state == "eye_confirm":
                view = eye.preview.copy()
                f = 640 / max(view.shape[:2])                    # fit a tall phone photo on screen too
                view = cv2.resize(view, (round(view.shape[1] * f), round(view.shape[0] * f)))
                text(view, "Green line = inner eyelid found.", (15, 30), 0.6)
                text(view, "SPACE = use this photo, R = retake, B = draw a box", (15, 60), 0.6)
                if eye.light:
                    text(view, f"{eye.light.capitalize()}: no anemia estimate. Retake {retake_tip(eye.light)}.", (15, 90), 0.6, AMBER)
                if key == ord(" "):
                    eye.preview = eye.source = None               # drop the photo
                    state = "result"
                elif key == ord("b"):
                    source, eye, message, state = eye.source, None, "", "eye_box"
                    drawer.reset()
                elif key == ord("r"):
                    eye, message, state = None, "", "eye_intro"
            elif state == "result":
                view = result_screen(meas, eye, cutoff)
                if key == ord("r"):
                    meas, eye, message = None, None, ""
                    use_photo = bool(args.photo)
                    if args.only == "eyelid":
                        state = "eye_intro"
                    else:
                        state, locked, t_start = "hr_intro", False, time.monotonic()
                        set_res(cap, 640, 480)
            cv2.imshow(win, view)
    finally:
        if hr is not None:
            hr.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def next_after_hr(args, cap) -> str:
    if args.only == "hr":
        return "result"
    unlock_camera(cap)
    set_res(cap, 1280, 720)          # more pixels for the eyelid (falls back silently if unsupported)
    return "eye_intro"


def set_res(cap, w, h):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH, help="face_landmarker.task path")
    ap.add_argument("--only", choices=("hr", "eyelid"), help="run just one step")
    ap.add_argument("--photo", help="eyelid photo file (JPG/PNG) to use instead of the webcam")
    args = ap.parse_args()
    if args.photo and not Path(args.photo).is_file():
        raise SystemExit(f"Photo file not found: {args.photo}")
    run(args)


if __name__ == "__main__":
    main()
