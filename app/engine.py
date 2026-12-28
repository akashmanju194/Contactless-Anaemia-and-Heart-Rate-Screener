"""The screening session: what is being measured, what the person should do next, and the answers.

Two worker threads read the camera (app/camera.py): one follows the face and the pulse, one looks for
the inner eyelid. The interface (app/server.py + app/ui) only calls act() and reads state().

Nothing is written to disk. Pictures live in memory until the session ends or restarts.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import replace

import cv2
import numpy as np

from app.camera import CameraLoop, Want
from app.checks import GOOD_FRAMES, EyeOutcome, check_picture, judge_looks, lamp_test
from tracks.heart_rate.accumulate import BPM_AXIS, PulseAccumulator, Settings
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH, FaceROITracker
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel

HEART_SIZE, EYE_SIZE = (640, 480), (1920, 1080)
MORE_SEC = 30.0                          # "Keep measuring" adds this much
NOTE_SEC = 20.0                          # how long "no other camera" stays on the screen
IDLE_SEC = 8.0                           # no interface has asked for this long: let go of the camera
GUIDE = (0.25, 0.2, 0.75, 0.8)           # eyelid: middle of the picture, used when nothing else is found

# What to tell the person, most important first. (code, sentence)
FACE_HINTS = {
    "no_face": "I can't see a face. Sit so that your whole face is in the picture.",
    "backlit": "The light is behind you. Turn so that the window lights your face.",
    "dark": "Your face is too dark. Face the window or switch on a lamp in front of you.",
    "glare": "The light on your face is too strong. Move out of direct sun.",
    "far": "Come a little closer to the camera.",
    "moving": "Keep your head still. Rest it against something if you can.",
    "slow": "The camera is running slowly. More light on your face usually fixes that.",
}
BLOCKING = ("no_face", "backlit", "dark", "glare", "far")
EYE_HINTS = {
    "no_eye": "Pull your lower eyelid down with a finger, look up, and bring that eye close to the camera.",
    "far": "Closer. The eyelid is still too small in the picture.",
    "too dark": "Too dark here. Turn your eye towards the light.",
    "blurry": "Blurry. Hold still, and move back a little if it stays blurry.",
    "good": "I can see it. Hold still.",
}


def face_quality(frame: np.ndarray, rois, history: deque, t: float, fps: float) -> tuple[list[str], dict]:
    """Which hints apply to this frame, and the four checks shown on screen."""
    if rois is None:
        history.clear()
        return ["no_face"], dict(face=False, light=None, distance=None, still=None)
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
    hints = [c for c, bad in (("backlit", skin < 90 and behind > 1.8 * skin), ("dark", skin < 45), ("glare", glare > 0.15),
                              ("far", (x1 - x0) < 0.10 * w), ("moving", moved > 0.10), ("slow", 0 < fps < 14)) if bad]
    return hints, dict(face=True, light=not {"backlit", "dark", "glare"} & set(hints), distance="far" not in hints,
                       still="moving" not in hints)


class Heart:
    """ready -> waiting (for a clear view) -> measuring -> done | failed (-> measuring again, evidence kept)"""

    def __init__(self):
        self.phase, self.hints, self.checks = "ready", ["no_face"], dict(face=False, light=None, distance=None, still=None)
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
        return found[:2] or ["The colour change in the skin was too faint to tell from camera noise. More even light on the face helps most."]

    def state(self) -> dict:
        ev = self.acc.latest if self.acc else None
        out = dict(phase=self.phase, checks=self.checks, hint=FACE_HINTS[self.hints[0]] if self.hints else "", blocked=bool({*self.hints} & {*BLOCKING}),
                   seconds=round(self.acc.seconds, 1) if self.acc else 0, pending=round(self.acc.pending, 1) if self.acc else 0,
                   limit=round(self.acc.s.max_sec) if self.acc else round(Settings().max_sec), earliest=Settings().min_sec, window=Settings().window_sec,
                   windows=[], spectrum=[], leading=None, result=None, why=[], reference=None)
        if ev is not None:
            out.update(windows=[round(float(b), 1) for b in ev.window_bpms], leading=round(ev.bpm, 1), contrast=round(ev.contrast, 2), votes=round(ev.votes, 2),
                       spectrum=[round(float(v), 3) for v in np.interp(np.arange(42, 181, 2), BPM_AXIS, ev.spectrum)])
        if self.phase == "done":
            out.update(result=dict(bpm=round(self.reading.bpm), confidence=self.reading.confidence, seconds=round(self.took)),
                       reference=None if self.reference is None else round(self.reference))
        if self.phase == "failed":
            out["why"] = self.why()
        return out


class Eye:
    """scanning -> confirm (outline shown) -> done;  draw = mark the eyelid by hand"""

    def __init__(self):
        self.phase, self.hint, self.source = "scanning", "no_eye", "camera"
        self.looks: deque = deque()                     # (time, frame, EyelidResult, box)
        self.box = None                                 # last found eyelid, as fractions of the frame
        self.outcome: EyeOutcome | None = None
        self.picture: np.ndarray | None = None          # full picture, for drawing a box
        self.lamps: list = []
        self.message = ""
        self.version = 0

    def look(self, t: float, frame: np.ndarray) -> None:
        r, box = eyelid.search(frame)
        if box is None:
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = (int(v * s) for v, s in zip(GUIDE, (w, h, w, h)))
            r = eyelid.analyse(frame[y0:y1, x0:x1])     # the eye may fill the picture, like the study photos
            if r.ok:
                box = (x0, y0, x1 - x0, y1 - y0)
        self.box = None if box is None else tuple(round(float(v) / s, 4) for v, s in zip(box, frame.shape[1::-1] * 2))
        self.looks.append((t, frame, r, box))
        while self.looks and (t - self.looks[0][0] > 3.0 or len(self.looks) > 14):
            self.looks.popleft()
        self.hint = "good" if r.ok else r.reason if r.reason in EYE_HINTS else "no_eye"

    @property
    def good(self) -> list:
        return [v for v in self.looks if v[2].ok]

    def show(self, outcome: EyeOutcome, picture: np.ndarray) -> None:
        self.version += 1
        self.outcome, self.picture, self.lamps, self.looks, self.message = outcome, picture, [], deque(), ""
        self.phase = "confirm"

    def ask_for_box(self, picture: np.ndarray, message: str) -> None:
        self.version += 1
        self.outcome, self.picture, self.message, self.looks, self.phase = None, picture, message, deque(), "draw"

    def forget_pictures(self) -> None:
        self.picture, self.lamps, self.looks = None, [], deque()
        if self.outcome:
            self.outcome.result = None

    def state(self) -> dict:
        o = self.outcome
        return dict(phase=self.phase, source=self.source, hint=EYE_HINTS[self.hint], seen=self.hint == "good", good=min(len(self.good), GOOD_FRAMES),
                    needed=GOOD_FRAMES, box=self.box, message=self.message, version=self.version,
                    lamps=[dict(name=n, flagged=c.flagged, ok=c.ok) for n, _, c in self.lamps],
                    outcome=None if o is None or not o.ok else dict(
                        flagged=o.flagged, route=o.route, problem=o.problem, score=None if o.score is None else round(o.score, 2),
                        frames=o.frames, agreeing=o.agreeing))


PHOTO_MESSAGES = {
    "unreadable": "That file could not be opened as a picture. Use a JPG or PNG.",
    "too small": "That picture is too small. Use the original photo rather than a thumbnail.",
    "too dark": "That photo is too dark to measure colour. Take another facing the light.",
    "blurry": "That photo is blurry. Take another and hold still for a moment before pressing.",
    "box too small": "That box is too small. Draw it around the whole red strip.",
}
NOT_FOUND = "I could not find the inner eyelid by myself. Mark it: drag a box around the red strip."


class Engine:
    def __init__(self, model: AnemiaModel | None, face_model=DEFAULT_MODEL_PATH, recording=None, study_photo=None):
        self.model, self.face_model = model, face_model
        self.recording, self.study_photo = recording, study_photo       # loaders, or None if the data isn't here
        self.camera = CameraLoop(recording)
        self.lock = threading.RLock()
        self.step, self.replay, self.index = "consent", False, 0
        self.device, self.switched = "", False      # id of the camera in use; the first one until someone switches
        self.alone_at = -NOTE_SEC            # when someone asked for another camera and there was none
        self.heart, self.eye = Heart(), Eye()
        self.polygons: dict = {}
        self.error = "" if face_model is None or face_model.exists() else "The face model is missing. Run scripts/get_model.sh once, then reopen the app."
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

    def do_begin(self, replay: bool = False) -> None:
        if replay and self.recording is None:
            raise ValueError("the study recording is not on this computer")
        self.heart, self.eye, self.replay, self.step = Heart(), Eye(), bool(replay), "heart"

    def do_go(self, step: str) -> None:
        if step not in ("heart", "eye", "result"):
            raise ValueError("no such step")
        if step == "eye" and (self.eye.phase == "done" or self.replay):
            self.eye.forget_pictures()
            self.eye = Eye()
            self.eye.source = "photo" if self.replay else "camera"     # a recorded session has no live eyelid
        if step == "result" and self.eye.phase != "done":
            self.eye.forget_pictures()
        if step == "heart" and self.heart.phase in ("done", "failed"):
            self.heart = Heart()
        if step != "heart" and self.heart.phase in ("waiting", "measuring"):
            self.heart = Heart()
        self.step = step

    def do_restart(self) -> None:
        self.eye.forget_pictures()
        self.heart, self.eye, self.step, self.replay = Heart(), Eye(), "consent", False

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
        if self.camera.devices is None:      # this system can't list its cameras: try the next number
            self.index = (self.index + 1) % 4
        else:
            new = self._other_camera()
            if new is None:
                self.alone_at = time.monotonic()
                return
            self.device = new.id
        self.switched, self.alone_at = True, -NOTE_SEC
        if self.heart.phase in ("waiting", "measuring"):                # never mix two cameras in one reading
            self.heart = Heart()
        if self.eye.phase == "scanning" and self.eye.source == "camera":
            self.eye = Eye()
        self.camera.want(Want())

    def _this_camera(self):
        return next((d for d in self.camera.devices or [] if d.id == self.device), None)

    def _other_camera(self):
        """The one after the camera in use, or None if there is no other."""
        there = self.camera.devices or []
        this = self._this_camera()
        if this is None:
            return next(iter(there), None)
        return there[(there.index(this) + 1) % len(there)] if len(there) > 1 else None

    def _camera_state(self) -> dict:
        this, other = self._this_camera(), self._other_camera()
        return dict(status=self.camera.status, fps=round(self.camera.fps), chosen=self.switched, name=this.name if this else "",
                    other=other.name if other else "", alone=other is None and time.monotonic() - self.alone_at < NOTE_SEC)

    def do_retry_camera(self) -> None:
        self.camera.want(Want())

    def do_eye_source(self, source: str) -> None:
        if source not in ("camera", "photo") or (self.replay and source == "camera"):
            raise ValueError("no such source")
        self.eye.forget_pictures()
        self.eye = Eye()
        self.eye.source = source

    def do_eye_take(self) -> None:
        """Take the picture now, whatever the scan thinks."""
        e = self.eye
        if e.phase != "scanning" or not e.looks:
            return
        good = e.good
        if good:
            self._settle(good)
        else:
            _, frame, _, _ = max(e.looks, key=lambda v: v[2].sharpness)
            e.ask_for_box(frame, NOT_FOUND)

    def do_eye_box(self, x: float, y: float, w: float, h: float) -> None:
        e = self.eye
        if e.picture is None or self.model is None:
            return
        H, W = e.picture.shape[:2]
        x, y, w, h = (float(np.clip(v, 0, 1)) for v in (x, y, w, h))
        box = (round(x * W), round(y * H), max(1, round(min(w, 1 - x) * W)), max(1, round(min(h, 1 - y) * H)))
        if min(box[2:]) < 8:
            e.message = PHOTO_MESSAGES["box too small"]
            return
        out = check_picture(e.picture, self.model, box=box)
        if out.ok:
            e.show(out, e.picture)
        else:
            e.message = PHOTO_MESSAGES.get(out.reason, "Nothing in that box looks like inner eyelid. Try a box closer to the red strip.")

    def do_eye_draw(self) -> None:
        if self.eye.picture is not None:
            self.eye.ask_for_box(self.eye.picture, "Drag a box around the red strip of the inner eyelid.")

    def do_eye_again(self) -> None:
        source = "camera" if self.eye.source == "camera" else "photo"
        self.eye.forget_pictures()
        self.eye = Eye()
        self.eye.source = source

    def do_eye_accept(self) -> None:
        if self.eye.phase == "confirm":
            self.eye.phase = "done"
            self.eye.forget_pictures()
            self.step = "result"

    def do_eye_lamps(self) -> None:
        if self.eye.phase == "confirm" and not self.eye.lamps:
            self.eye.lamps = lamp_test(self.eye.outcome, self.model)

    def do_study_photo(self) -> None:
        if self.study_photo is None:
            raise ValueError("the study photos are not on this computer")
        self.photo(self.study_photo(), "study")

    def do_quit(self) -> None:
        self.closing = True
        self.camera.stop()

    def photo(self, img: np.ndarray | None, source: str = "photo") -> None:
        """A photo file, already decoded in memory."""
        with self.lock:
            self.eye.forget_pictures()
            self.eye = Eye()
            self.eye.source = source
            out = check_picture(img, self.model)
            if out.ok:
                self.eye.show(out, img)
            elif out.reason == eyelid.NOT_FOUND:
                self.eye.ask_for_box(img, NOT_FOUND)
            else:
                self.eye.message = PHOTO_MESSAGES.get(out.reason, out.reason)

    # ------------------------------------------------ what the interface shows
    def state(self) -> dict:
        self.last_seen = time.monotonic()
        with self.lock:
            self._aim_camera()
            return dict(step=self.step, replay=self.replay, error=self.error, camera=self._camera_state(),
                        can=dict(replay=self.recording is not None, study_photo=self.study_photo is not None, eye=self.model is not None),
                        heart=self.heart.state(), eye=self.eye.state())

    def preview(self, after: int) -> tuple[int, bytes] | None:
        """The newest camera picture as JPEG, mirrored, with what is being measured drawn on it."""
        self.last_seen = time.monotonic()
        got = self.camera.latest(after)
        if got is None:
            return None
        n, _, frame = got
        view = frame.copy()
        ink, paper = (43, 24, 163), (236, 241, 238)
        if self.step == "heart":
            for name, poly in self.polygons.items():
                if name != "face":
                    cv2.polylines(view, [cv2.convexHull(poly)], True, paper, 3, cv2.LINE_AA)
                    cv2.polylines(view, [cv2.convexHull(poly)], True, ink, 1, cv2.LINE_AA)
        if view.shape[1] > 1280:
            view = cv2.resize(view, (1280, round(view.shape[0] * 1280 / view.shape[1])), interpolation=cv2.INTER_AREA)
        if not self.replay:
            view = cv2.flip(view, 1)
        return n, cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    def picture(self, name: str) -> bytes | None:
        with self.lock:
            e = self.eye
            if name == "outline" and e.outcome is not None and e.outcome.result is not None:
                img = e.outcome.outline()
            elif name == "whole" and e.picture is not None:
                f = min(1.0, 1400 / max(e.picture.shape[:2]))
                img = cv2.resize(e.picture, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            elif name.startswith("lamp") and name[4:].isdigit() and int(name[4:]) < len(e.lamps):
                img = e.lamps[int(name[4:])][1]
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
            if not self.device and self.camera.devices:              # by id: a phone that joins can move the numbers
                self.device = self.camera.devices[0].id
            want = Want("camera", self.index, HEART_SIZE if self.step == "heart" else EYE_SIZE, self.device)
        self.camera.keep_queue = self.step == "heart"
        if want != self.camera.wanted:
            self.camera.want(want)

    def _settle(self, good: list) -> None:
        out = judge_looks([v[2] for v in good], self.model)
        best = max(good, key=lambda v: v[2].sharpness)
        self.eye.show(out, best[1]) if out.ok else self.eye.ask_for_box(best[1], NOT_FOUND)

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
                self.polygons = rois.polygons if rois else {}
                if n % 3 == 0 or rois is None:
                    heart.hints, heart.checks = face_quality(frame, rois, history, t, self.camera.fps)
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
            if self.step != "eye" or self.eye.phase != "scanning" or self.eye.source != "camera" or self.model is None:
                time.sleep(0.1)
                continue
            got = self.camera.latest(seen, 0.5)
            if got is None:
                continue
            seen, t, frame = got
            eye = self.eye
            probe = Eye()
            probe.looks = eye.looks.copy()
            probe.look(t, frame)                          # slow part, outside the lock
            with self.lock:
                if self.eye is not eye or eye.phase != "scanning":
                    continue
                eye.looks, eye.hint, eye.box = probe.looks, probe.hint, probe.box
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
