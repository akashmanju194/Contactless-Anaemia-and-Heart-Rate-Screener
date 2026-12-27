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
O = open another photo, R = retake / restart, B = draw a box around the inner eyelid, S = skip a step, Q = quit.

If the inner eyelid is not found automatically, the photo is shown so you can drag a box
around it with the mouse; only the inside of the box is then searched.

Privacy: no photo or video is ever written to disk. Frames stay in memory and
the eyelid photo is dropped as soon as the result is shown. A --photo file is
only read, never copied or changed.

This is a screening tool, not a diagnosis.
"""

from __future__ import annotations

import argparse
from functools import partial
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.start import choose_photo, consent
from tracks.heart_rate.measurement import MEASUREMENT_SEC, Measurement, combine
from tracks.heart_rate.pipeline import HeartRatePipeline
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel, features, unstable_exposure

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
    lamp_preview: np.ndarray | None = None


def guide_box(shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0, x1, y1 = GUIDE_BOX
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def check_eyelid(crops: list[np.ndarray], model: AnemiaModel, box=None, *, stability=False) -> EyelidOutcome:
    """Pick the sharpest crop, check quality, find the inner eyelid (inside `box` if given), estimate risk."""
    results = [eyelid.analyse(c, box=box) for c in crops]
    i = max(range(len(crops)), key=lambda k: (results[k].ok, results[k].sharpness))
    best, source = results[i], crops[i]
    if not best.ok:
        return EyelidOutcome(False, best.reason, source=source)
    x = features(best.image, best.mask)
    if x is None:
        return EyelidOutcome(False, eyelid.NOT_FOUND, source=source)
    light = model.colour_problem(x, best.image, best.mask)
    p = None if light else model.probability(x)
    if stability and p is not None and unstable_exposure(model, best.image, best.mask, p >= model.threshold):
        light, p = "unstable lighting", None
    prev = cv2.resize(best.image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = cv2.resize(best.mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(prev, cnts, -1, (0, 255, 0), 2)
    return EyelidOutcome(True, "", p, None if light else p >= model.threshold, prev, source,
                          light=light, lamp_preview=best.image)


def lamp_screen(image, model):
    """In-memory stress demonstration. Simulated inputs cannot be used as screening results."""
    canvas = np.full((520, 960, 3), (37, 29, 19), np.uint8)
    text(canvas, "Lighting experiment / simulation only", (24, 50), .85, box=False)
    text(canvas, "Each sample is checked again with automatic region selection.", (24, 88), .58, GREY, 1, False)
    for i, (label, gain) in enumerate([("Original crop", (1, 1, 1)), ("Warm", (.7, 1, 1.1)), ("Dim", (.7,) * 3)]):
        sample = np.clip(image * np.array(gain), 0, 255).astype(np.uint8)
        check = check_eyelid([sample], model)
        thumb, _ = fit(sample, 284, 218)
        x = 22 + i * 315
        canvas[120:120+thumb.shape[0], x:x+thumb.shape[1]] = thumb
        text(canvas, label, (x, 375), .65, WHITE, 2, False)
        status = "Rejected" if check.at_risk is None else "Above cut-off" if check.at_risk else "Below cut-off"
        text(canvas, status, (x, 410), .55, AMBER, 1, False)
    text(canvas, "L = back to original. These variants are never used for your result.", (24, 482), .6, WHITE, 1, False)
    return canvas


def check_photo_file(path: str, model: AnemiaModel, *, stability=False) -> EyelidOutcome:
    """Eyelid check on a photo file instead of the webcam (read only; nothing is saved)."""
    try:
        img = eyelid.read_photo(path)
    except (OSError, cv2.error):
        img = None
    if img is not None and (min(img.shape[:2]) < 64 or max(img.shape[:2]) > 8 * min(img.shape[:2])):
        return EyelidOutcome(False, "use a larger, less cropped photo")
    if img is None:
        return EyelidOutcome(False, "could not read the photo file - use JPG or PNG")
    return check_eyelid([img], model, stability=stability)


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
    if eye.at_risk is None:
        return "No estimate - please retake", AMBER
    return ("Flagged - confirm with a blood test", AMBER) if eye.at_risk else (
        "Below threshold - anemia is still possible", WHITE)


# ---------------------------------------------------------------- drawing
def text(img, s, org, scale=0.7, color=WHITE, thick=2, box=True):
    """Text on a dark box, so it stays readable over any camera image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(s, font, scale, thick)[0][0]
    scale *= min(1., (img.shape[1] - org[0] - 12) / max(width, 1))
    if box:
        (w, h), base = cv2.getTextSize(s, font, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + base + 4), (20, 20, 20), -1)
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def result_screen(m: Measurement | None, eye: EyelidOutcome | None, *, allow_photo=True) -> np.ndarray:
    img = np.full((520, 860, 3), 30, np.uint8)
    text(img, "Screening result", (30, 55), 1.1, WHITE, 2, box=False)
    hr_s, hr_ok = hr_text(m)
    text(img, "Heart rate:", (30, 120), 0.8, box=False)
    text(img, hr_s, (260, 120), 0.9, GREEN if hr_ok else AMBER, box=False)
    if hr_ok:
        text(img, f"(confidence {m.confidence})", (420, 120), 0.6, GREY, 1, box=False)
    if eye is not None:
        adv, col = advice(eye)
        text(img, "Experimental anemia screen", (30, 185), .72, GREY, 1, box=False)
        cv2.rectangle(img, (30, 215), (830, 295), col, 2)
        text(img, adv, (50, 265), .85, col, 2, box=False)
        detail = eye.light or "Eyelid colour cannot confirm or exclude anemia. No reliable Hb range."
        text(img, detail, (30, 345), .61, WHITE, 1, box=False)
    else:
        text(img, "Eyelid check skipped", (30, 230), .7, GREY, 1, box=False)
    text(img, NOTE, (30, 400), .72, WHITE, 2, box=False)
    text(img, "R = restart    Q = quit" + ("    O = another photo" if allow_photo else ""),
         (30, 477), .6, GREY, 1, box=False)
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
    win = "Anemia + heart-rate screener"
    cv2.namedWindow(win)
    try:
        original = vars(args).copy()
        message = ""
        while consent(win, args, message):
            message = ""
            try:
                model = AnemiaModel.load() if args.only != "hr" else None
            except (ValueError, OSError, KeyError) as exc:
                raise SystemExit(f"Cannot load anemia model: {exc}. Try --only hr.") from exc
            cap = None if args.only == "eyelid" and args.photo else cv2.VideoCapture(args.camera)
            try:
                if cap is not None and not cap.isOpened():
                    if args.only == 'hr':
                        raise SystemExit("Camera unavailable. Check camera access in System Settings.")
                    message = "Camera unavailable. O opens a photo. SPACE retries camera access."
                    continue
                outcome = session(args, win, model, cap)
                if not outcome:
                    return
                if outcome == "camera_error":
                    message = "No camera frame. Check access or retry."
                vars(args).update(original)
            finally:
                if cap is not None and cap.isOpened():
                    cap.release()
    finally:
        cv2.destroyAllWindows()


def session(args, win, model, cap):
    analyse = partial(check_eyelid, model=model, stability=args.stability)
    state = "eye_intro" if args.only == "eyelid" else "hr_intro"
    meas: Measurement | None = None
    eye: EyelidOutcome | None = None
    hr: HRMeasurer | None = None
    message, crops, t_start, locked = "", [], time.monotonic(), False
    source, drawer = None, BoxDrawer()   # photo being boxed by hand (memory only)
    cv2.setMouseCallback(win, drawer.on_mouse)
    use_photo = bool(args.photo)         # eyelid step: photo file (True) or webcam (False)
    if cap is not None:
        set_res(cap, 640, 480)
        if state == "eye_intro":
            set_res(cap, 1280, 720)
    try:
        while True:
            if cap is None or state in ("eye_box", "eye_confirm", "lamp", "result") or (state == "eye_intro" and use_photo):
                ok, frame = True, np.full((520, 860, 3), 30, np.uint8)
            else:
                ok, frame = cap.read()
            if not ok:
                return "camera_error"
            t = time.monotonic()
            view = cv2.flip(frame, 1)
            key = cv2.waitKey(20 if cap is None or state in ("eye_box", "eye_confirm", "lamp", "result") else 1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key == ord("o") and model is not None and state in ("eye_intro", "eye_confirm", "eye_box", "result"):
                try:
                    path = choose_photo()
                except RuntimeError as error:
                    path, message, state = None, str(error), "eye_intro"
                    eye = source = out = None
                if path:
                    args.photo, use_photo, state = path, True, "eye_intro"
                    eye = source = out = None
                    message = ""
                    drawer.reset()
                    continue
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
                text(view, "Photo selected. O = choose another JPG or PNG", (20, 75), 0.6)
                text(view, "Press SPACE to check it." + ("" if cap is None else "  C = use the webcam instead.")
                     + "  S = skip", (20, 105), 0.6)
                if message:
                    text(view, message, (20, 140), 0.7, AMBER)
                if key == ord(" "):
                    out = check_photo_file(args.photo, model, stability=args.stability)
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
                text(view, "Bring your eye close so the red inner eyelid fills the box. SPACE = capture, O = open photo.", (20, 105), 0.6)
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
                    out = analyse(crops)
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
                text(view, "R = retake, O = another photo, S = skip", (15, 60), 0.6)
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
                    out = analyse([source], box=tuple(round(v / f) for v in box))
                    if out.ok:
                        eye, source, message, state = out, None, "", "eye_confirm"
                    else:
                        message = f"Nothing usable in that box ({out.reason}). Try again, or R = retake."
            elif state == "lamp":
                view = lamp
                if key == ord("l"):
                    state, lamp = "eye_confirm", None
            elif state == "eye_confirm":
                view = eye.preview.copy()
                f = 640 / max(view.shape[:2])                    # fit a tall phone photo on screen too
                view = cv2.resize(view, (round(view.shape[1] * f), round(view.shape[0] * f)))
                view = cv2.copyMakeBorder(view, 135, 0, 0, max(0, 740 - view.shape[1]),
                                          cv2.BORDER_CONSTANT, value=(30, 30, 30))
                text(view, "Confirm only if the green outline follows the inner lower eyelid.", (15, 30), 0.6)
                text(view, "SPACE = use this photo, R = retake, B = draw a box, O = open another", (15, 60), 0.6)
                text(view, "L = simulate lighting changes", (15, 119), 0.55, GREY)
                if eye.light:
                    text(view, f"{eye.light.capitalize()}: no anemia estimate. Retake {retake_tip(eye.light)}.", (15, 90), 0.6, AMBER)
                if key == ord("l"):
                    lamp, state = lamp_screen(eye.lamp_preview, model), "lamp"
                elif key == ord(" "):
                    eye.preview = eye.source = eye.lamp_preview = None               # drop the photo
                    state = "result"
                elif key == ord("b"):
                    source, eye, message, state = eye.source, None, "", "eye_box"
                    drawer.reset()
                elif key == ord("r"):
                    eye, message, state = None, "", "eye_intro"
            elif state == "result":
                if cap is not None:
                    cap.release()
                    cap = None
                view = result_screen(meas, eye, allow_photo=model is not None)
                if key == ord("r"):
                    return True
            out = None
            cv2.imshow(win, view)
    finally:
        if hr is not None:
            hr.close()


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
    ap.add_argument("--stability", action="store_true", help="withhold scores that change under simulated exposure shifts")
    ap.add_argument("--photo", help="eyelid photo file (JPG/PNG) to use instead of the webcam")
    args = ap.parse_args()
    if args.photo and args.only == "hr":
        ap.error("--photo requires an eyelid step")
    if args.photo and not Path(args.photo).is_file():
        raise SystemExit(f"Photo file not found: {args.photo}")
    run(args)


if __name__ == "__main__":
    main()
