"""The screening session: what is being measured, what the person should do next, and the answers.

Two worker threads read the camera (app/camera.py): one follows the face and the pulse, one looks for
the inner eyelid. The interface (app/server.py + app/ui) only calls act() and reads state().

Nothing is written to disk. Pictures live in memory until the session ends or restarts.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import Counter, deque
from dataclasses import replace

import cv2
import numpy as np

from app.camera import CameraLoop, Want
from app.checks import Look, check_picture, measure_frames
from tracks.heart_rate.accumulate import PulseAccumulator, Settings
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH, FaceROITracker
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.pallor import PallorModel

HEART_SIZE, EYE_SIZE = (640, 480), (1920, 1080)
MORE_SEC = 30.0                          # "Keep measuring" adds this much
IDLE_SEC = 8.0                           # no interface has asked for this long: let go of the camera
GOOD_FRAMES = 4                          # live eyelid: matching clear frames before the picture is taken
LIVE_SCORE = 0.8                         # live eyelid: how sure the finder must be,
LIVE_WIDTH = 0.12                        # how wide the eyelid must be in the frame,
LIVE_SHARP = 1.0                         # and how sharp

# What to tell the person, most important first. (code, sentence)
FACE_HINTS = {
    "no_face": "Sit so your whole face is in the picture.",
    "backlit": "The light is behind you. Turn to face the window.",
    "dark": "Too dark. Face a window or a lamp.",
    "glare": "Too bright. Move out of the sun.",
    "far": "Come a little closer.",
    "moving": "Keep your head still.",
    "slow": "The camera is slow. More light will help.",
}
BLOCKING = ("no_face", "backlit", "dark", "glare", "far")
EYE_HINTS = {
    "no_eye": "Pull your lower eyelid down with a finger and look up.",
    eyelid.TOO_FAR: "Come closer to the camera.",
    eyelid.TOO_DARK: "Too dark. Turn towards the light.",
    eyelid.TOO_BRIGHT: "Too bright. Turn away from the lamp or the sun.",
    "blurry": "Hold still.",
    "good": "Good. Hold still.",
}


def face_quality(frame: np.ndarray, rois, history: deque, t: float, fps: float) -> list[str]:
    """Which hints apply to this frame, most important first."""
    if rois is None:
        history.clear()
        return ["no_face"]
    poly = rois.polygons["face"]
    (x0, y0), (x1, y1) = poly.min(0), poly.max(0)
    h, w = frame.shape[:2]
    skin = float(rois.mean_rgb @ [0.299, 0.587, 0.114])
    small = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY).astype(float)
    away = np.ones_like(small, bool)
    away[max(0, y0 // 8 - 3):y1 // 8 + 3, max(0, x0 // 8 - 3):x1 // 8 + 3] = False
    behind = float(small[away].mean()) if away.any() else skin
    face = frame[max(0, y0):y1, max(0, x0):x1]
    glare = float((face[::4, ::4].min(axis=2) >= 250).mean()) if face.size else 0.0
    history.append((t, poly.mean(0) / max(1.0, x1 - x0)))
    while history and t - history[0][0] > 1.0:
        history.popleft()
    path = np.array([p for _, p in history])
    moved = float(np.linalg.norm(path.max(0) - path.min(0))) if len(path) > 1 else 0.0
    return [c for c, bad in (("backlit", skin < 90 and behind > 1.8 * skin), ("dark", skin < 45), ("glare", glare > 0.15),
                             ("far", (x1 - x0) < 0.10 * w), ("moving", moved > 0.10), ("slow", 0 < fps < 14)) if bad]


class Heart:
    """ready -> waiting (for a clear view) -> measuring -> done | failed (-> measuring again, evidence kept)"""

    def __init__(self):
        self.phase, self.hints = "ready", ["no_face"]
        self.acc: PulseAccumulator | None = None
        self.reading = None
        self.trouble: Counter = Counter()
        self.reference: float | None = None
        self.clear_since: float | None = None
        self.began = self.last_check = 0.0
        self.took = 0.0

    def start(self) -> None:
        self.__init__()
        self.phase, self.acc, self.began = "waiting", PulseAccumulator(), time.monotonic()

    def more(self) -> None:
        self.acc.s = replace(self.acc.s, max_sec=self.acc.seconds + MORE_SEC)
        self.reading, self.phase, self.clear_since = None, "waiting", None
        self.trouble.clear()

    def feed(self, t: float, rois) -> None:
        if self.phase == "waiting":
            blocked = [h for h in self.hints if h in BLOCKING]
            if blocked:
                # a face that stays visible in imperfect light is still worth trying after a few seconds
                self.clear_since = None
                if "no_face" in blocked or time.monotonic() - self.began < 6:
                    return
            self.clear_since = t if self.clear_since is None else self.clear_since
            if t - self.clear_since >= 1.0 or blocked:
                self.phase, self.last_check = "measuring", t
        if self.phase != "measuring":
            return
        if rois is not None:
            self.acc.add(t, {"all": rois.mean_rgb, "face": rois.roi_rgb["face"]})
        if t - self.last_check >= 1.0:
            self.last_check = t
            self.trouble.update(self.hints)
            done = self.acc.check()
            if done:
                self.reading, self.took = done, self.acc.seconds
                self.phase = "done" if done.bpm is not None else "failed"

    def why(self) -> list[str]:
        """After a failure: what got in the way, worst first."""
        n = max(1.0, self.acc.s.max_sec)
        found = [FACE_HINTS[c] for c, k in self.trouble.most_common() if k >= 0.15 * n]
        return found[:2] or ["More light on your face usually helps."]

    def state(self) -> dict:
        out = dict(phase=self.phase, hint=FACE_HINTS[self.hints[0]] if self.hints else "", blocked=bool({*self.hints} & {*BLOCKING}),
                   seconds=round(max(self.acc.seconds, min(self.acc.pending, 8.0)), 1) if self.acc else 0,
                   limit=round(self.acc.s.max_sec) if self.acc else round(Settings().max_sec), result=None, why=[], reference=None)
        if self.phase == "done":
            out.update(result=dict(bpm=round(self.reading.bpm), confidence=self.reading.confidence),
                       reference=None if self.reference is None else round(self.reference))
        if self.phase == "failed":
            out["why"] = self.why()
        return out


_versions = itertools.count(1)            # every picture shown gets its own number, so the page never shows an old one


class Eye:
    """scanning (camera on, or waiting for a photo) -> answer;  draw = the person marks the eyelid"""

    def __init__(self, source: str = "camera"):
        self.phase, self.hint, self.source = "scanning", "no_eye", source
        self.frames: deque = deque()                    # (time, frame, EyelidResult)
        self.box = None                                 # last found eyelid, as fractions of the frame
        self.numbers: list[float] = []                  # one per picture used
        self.shown: Look | None = None                  # the picture on screen
        self.picture: np.ndarray | None = None          # the same, whole, for marking by hand
        self.message = ""
        self.version = next(_versions)

    def look(self, t: float, frame: np.ndarray) -> None:
        r = eyelid.analyse(frame, thorough=False)
        if r.box is None or r.score < LIVE_SCORE:
            r.ok, r.box, r.reason = False, None, "no_eye"
        elif r.box[2] < LIVE_WIDTH * frame.shape[1]:
            r.ok, r.reason = False, eyelid.TOO_FAR
        elif r.ok and r.sharpness < LIVE_SHARP:
            r.ok, r.reason = False, "blurry"
        self.box = None if r.box is None else tuple(round(float(v) / s, 4) for v, s in zip(r.box, frame.shape[1::-1] * 2))
        self.frames.append((t, frame, r))
        while t - self.frames[0][0] > 3.0 or len(self.frames) > 12:
            self.frames.popleft()
        self.hint = "good" if r.ok else r.reason

    @property
    def good(self) -> list:
        return [v for v in self.frames if v[2].ok]

    def use(self, look: Look, picture: np.ndarray, instead: bool = False) -> None:
        """Count this picture. `instead`: it is the last picture again, marked by hand."""
        if instead and self.numbers and self.shown is not None:
            self.numbers.pop()
        self.numbers.append(look.redness)
        self.shown, self.picture, self.message, self.phase = look, picture, "", "answer"
        self.frames.clear()
        self.version = next(_versions)

    def ask_for_box(self, picture: np.ndarray, message: str) -> None:
        if picture is not self.picture:
            self.shown = None
        self.picture, self.message, self.phase = picture, message, "draw"
        self.frames.clear()
        self.version = next(_versions)

    def another(self) -> "Eye":
        """Start on the next picture of the same person, keeping the numbers so far."""
        e = Eye(self.source)
        e.numbers = self.numbers
        return e

    def state(self, model: PallorModel | None) -> dict:
        answer = model.answer(self.numbers) if self.phase == "answer" else None
        return dict(phase=self.phase, source=self.source, hint=EYE_HINTS[self.hint], seen=self.hint == "good", box=self.box,
                    message=self.message, version=self.version, pictures=len(self.numbers), answer=answer,
                    mixed=bool(answer) and model.contradict(self.numbers))


PHOTO_MESSAGES = {
    "unreadable": "This file did not open. Try another photo.",
    "too small": "This photo is too small. Use the original photo.",
    eyelid.TOO_DARK: "This photo is too dark. Take a new one near a window.",
    eyelid.TOO_BRIGHT: "This photo is too bright. Take a new one without flash or direct sun.",
    eyelid.TOO_FAR: "The eye is too small in this photo. Take one from closer.",
    eyelid.BOX_SMALL: "That box is too small. Draw it around the whole red part.",
}
MARK_IT = "Draw a box around the red part, below the eye."


class Engine:
    def __init__(self, model: PallorModel | None, face_model=DEFAULT_MODEL_PATH, recording=None):
        self.model, self.face_model = model, face_model
        self.recording = recording                     # loads a recorded study video, or None
        self.camera = CameraLoop(recording)
        self.lock = threading.RLock()
        self.step, self.replay, self.index = "home", False, 0
        self.heart, self.eye = Heart(), Eye()
        self.error = "" if face_model is None or face_model.exists() else "A file is missing, so heart rate will not work. Run scripts/get_model.sh once."
        self.last_seen = time.monotonic()
        self.closing = False
        self._threads = [threading.Thread(target=f, daemon=True, name=f.__name__) for f in (self._follow_pulse, self._watch_eye, self._watch_idle)]

    def start(self) -> None:
        for t in self._threads:
            t.start()

    # ------------------------------------------------ what the interface can ask for
    def act(self, action: str, data: dict) -> None:
        handler = getattr(self, f"do_{action}", None)
        if handler is None:
            raise ValueError(f"unknown action {action!r}")
        with self.lock:
            handler(**data)
            self._aim_camera()

    def do_go(self, step: str, replay: bool = False) -> None:
        """Open a screen, always fresh. Going home drops every picture."""
        if step not in ("home", "heart", "eye"):
            raise ValueError("no such screen")
        if replay and (self.recording is None or step != "heart"):
            raise ValueError("there is no recording for this")
        self.heart, self.eye, self.replay, self.step = Heart(), Eye(), bool(replay), step

    def do_heart_start(self) -> None:
        self.camera.clear_queue()
        self.heart.start()

    def do_heart_stop(self) -> None:
        self.heart = Heart()

    def do_heart_more(self) -> None:
        if self.heart.phase == "failed":
            self.camera.clear_queue()
            self.heart.more()

    def do_switch_camera(self) -> None:
        self.index = (self.index + 1) % 4
        self.camera.want(Want())

    def do_retry_camera(self) -> None:
        self.camera.want(Want())

    def do_eye_take(self) -> None:
        """Take the picture now, whatever the scan thinks."""
        e = self.eye
        if e.phase != "scanning" or not e.frames or self.model is None:
            return
        if e.good:
            self._settle(e.good)
        else:
            frame = max(e.frames, key=lambda v: v[2].sharpness)[1]
            self._try(frame, check_picture(frame, self.model))

    def do_eye_box(self, x: float, y: float, w: float, h: float) -> None:
        e = self.eye
        if e.picture is None or self.model is None:
            return
        H, W = e.picture.shape[:2]
        x, y, w, h = (float(np.clip(v, 0, 1)) for v in (x, y, w, h))
        box = (round(x * W), round(y * H), max(1, round(min(w, 1 - x) * W)), max(1, round(min(h, 1 - y) * H)))
        look = check_picture(e.picture, self.model, box=box) if min(box[2:]) >= 8 else Look(False, eyelid.BOX_SMALL)
        if look.ok:
            e.use(look, e.picture, instead=True)
        else:
            e.message = PHOTO_MESSAGES.get(look.reason, MARK_IT)

    def do_eye_draw(self) -> None:
        if self.eye.picture is not None:
            self.eye.ask_for_box(self.eye.picture, MARK_IT)

    def do_eye_more(self) -> None:
        self.eye = self.eye.another()

    def do_eye_again(self) -> None:
        self.eye = Eye(self.eye.source)

    def do_eye_camera(self) -> None:
        self.eye = self.eye.another()
        self.eye.source = "camera"

    def do_quit(self) -> None:
        self.closing = True
        self.camera.stop()

    def photo(self, img: np.ndarray | None, more: bool = False) -> None:
        """A photo file, already decoded in memory. `more`: another photo of the same person."""
        if self.model is None:
            return
        look = check_picture(img, self.model)                    # slow part, outside the lock
        with self.lock:
            if self.step != "eye":
                return
            if not more:
                self.eye = Eye()
            self.eye.source = "photo"
            self._try(img, look)
            self._aim_camera()

    def _try(self, img, look: Look) -> None:
        """Use a picture, or say what is wrong with it. One bad photo never throws away the good ones."""
        e = self.eye
        if look.ok:
            e.use(look, img)
        elif look.reason == eyelid.NOT_FOUND and not e.numbers:
            e.ask_for_box(img, "I could not find it. " + MARK_IT)
        else:
            text = PHOTO_MESSAGES.get(look.reason, "I could not find the eyelid in one photo.")
            e.message = f"One photo was left out. {text}" if e.numbers else text
            if e.numbers and e.shown is not None:
                e.phase = "answer"

    # ------------------------------------------------ what the interface shows
    def state(self) -> dict:
        self.last_seen = time.monotonic()
        with self.lock:
            self._aim_camera()
            return dict(step=self.step, replay=self.replay, error=self.error, camera=dict(status=self.camera.status, index=self.index),
                        can=dict(recording=self.recording is not None, eye=self.model is not None),
                        rates=self.model.info if self.model else {}, heart=self.heart.state(), eye=self.eye.state(self.model))

    def preview(self, after: int) -> tuple[int, bytes] | None:
        """The newest camera picture as JPEG, mirrored."""
        self.last_seen = time.monotonic()
        got = self.camera.latest(after)
        if got is None:
            return None
        n, _, view = got
        if view.shape[1] > 1280:
            view = cv2.resize(view, (1280, round(view.shape[0] * 1280 / view.shape[1])), interpolation=cv2.INTER_AREA)
        if not self.replay:
            view = cv2.flip(view, 1)
        return n, cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    def picture(self, name: str) -> bytes | None:
        with self.lock:
            e = self.eye
            if name == "outline" and e.shown is not None:
                img = e.shown.outline()
            elif name == "whole" and e.picture is not None:
                f = min(1.0, 1400 / max(e.picture.shape[:2]))
                img = cv2.resize(e.picture, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            else:
                return None
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    # ------------------------------------------------ workers
    def _aim_camera(self) -> None:
        """Camera on only while a step needs it and an interface is open."""
        on = self.step == "heart" or (self.step == "eye" and self.eye.source == "camera" and self.eye.phase == "scanning")
        if not on or self.closing:
            want = Want()
        elif self.step == "heart" and self.replay:
            want = Want("recording")
        else:
            want = Want("camera", self.index, HEART_SIZE if self.step == "heart" else EYE_SIZE)
        self.camera.keep_queue = self.step == "heart"
        if want != self.camera.wanted:
            self.camera.want(want)

    def _settle(self, good: list) -> None:
        look = measure_frames([v[2] for v in good], self.model)
        self.eye.use(look, next(v[1] for v in good if v[2] is look.result))

    def _follow_pulse(self) -> None:
        tracker, last_t, history, n = None, None, deque(), 0
        while not self.closing:
            got = self.camera.next_frame()
            if got is None or self.step != "heart" or self.error:
                continue
            t, frame = got
            try:
                tracker = tracker or FaceROITracker(self.face_model, skin_filter=False, face_region=True)
                rois = tracker.process(frame, int(t * 1000))
            except (RuntimeError, ValueError, FileNotFoundError) as exc:
                self.error = f"Face tracking stopped working ({exc}). Close the app and open it again."
                continue
            with self.lock:
                heart, n = self.heart, n + 1
                if n % 3 == 0 or rois is None:
                    heart.hints = face_quality(frame, rois, history, t, self.camera.fps)
                heart.feed(t, rois)
                if heart.phase == "done" and self.replay and heart.reference is None:
                    heart.reference = self._reference(heart)

    def _reference(self, heart: Heart) -> float | None:
        """Recorded example only: what the study's finger sensor said over the same stretch."""
        rec = self.recording()
        span = time.monotonic() - heart.began
        hr = rec.gt_hr[(rec.gt_time >= 0) & (rec.gt_time <= span + 10)] if rec.gt_hr is not None else np.array([])
        hr = hr[np.isfinite(hr)]
        return float(np.median(hr)) if len(hr) else None

    def _watch_eye(self) -> None:
        seen = -1
        while not self.closing:
            eye = self.eye
            if self.step != "eye" or eye.phase != "scanning" or eye.source != "camera" or self.model is None:
                time.sleep(0.1)
                continue
            got = self.camera.latest(seen, 0.5)
            if got is None:
                continue
            seen, t, frame = got
            probe = Eye()
            probe.frames = eye.frames.copy()
            probe.look(t, frame)                          # slow part, outside the lock
            with self.lock:
                if self.eye is not eye or eye.phase != "scanning" or eye.source != "camera":
                    continue
                eye.frames, eye.hint, eye.box = probe.frames, probe.hint, probe.box
                if len(eye.good) >= GOOD_FRAMES and eye.hint == "good":
                    self._settle(eye.good)
                    self._aim_camera()

    def _watch_idle(self) -> None:
        """The page was closed or reloaded: switch the camera off until someone looks again."""
        while not self.closing:
            time.sleep(1.0)
            if time.monotonic() - self.last_seen > IDLE_SEC and self.camera.wanted.kind != "off":
                with self.lock:
                    if self.heart.phase in ("waiting", "measuring"):
                        self.heart = Heart()
                    self.camera.want(Want())
