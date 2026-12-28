"""The app from consent to result with a pretend camera, and the local server's locks. No real camera or network."""
import json
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from app.camera import CameraLoop, Want
from app.devices import Device
from app.engine import Engine, Eye
from app.server import make_server
from tests.test_screener import dummy_model, eye_like


def colours(bpm, t, rng, noise=.0015):
    pulse = .004 * np.sin(2 * np.pi * bpm / 60 * t)
    return np.array([150, 110, 95]) * (1 + pulse * np.array([.35, 1, .6]) + rng.normal(0, noise, 3))


def face(rgb):
    square = np.array([[200, 100], [440, 100], [440, 380], [200, 380]], np.int32)
    return SimpleNamespace(mean_rgb=rgb, roi_rgb={"face": rgb}, polygons={"face": square})


class PretendCamera:
    """Stands in for cv2.VideoCapture."""
    works = True

    def __init__(self, index):
        self.size = [0, 0]

    def isOpened(self):
        return self.works

    def set(self, prop, value):
        self.size[0 if prop == 3 else 1] = int(value)

    def read(self):
        time.sleep(.01)
        return True, np.full((self.size[1], self.size[0], 3), 120, np.uint8)

    def release(self):
        pass


class Flow(unittest.TestCase):
    def engine(self, **kw):
        e = Engine(dummy_model(), Path(__file__), **kw)
        self.addCleanup(e.do_quit)
        return e

    def measure(self, e, bpm, seconds, noise=.0015, missing=()):
        rng = np.random.default_rng(1)
        e.heart.hints = []
        for i in range(int(seconds * 30)):
            t = i / 30
            gone = any(a <= t < b for a, b in missing)
            e.heart.feed(t, None if gone else face(colours(bpm, t, rng, noise)))
            if e.heart.phase in ("done", "failed"):
                return t
        return seconds

    def test_heart_rate_finishes_early(self):
        e = self.engine()
        e.act("begin", {})
        e.act("heart_start", {})
        took = self.measure(e, 72, 70)
        s = e.state()["heart"]
        self.assertEqual(s["phase"], "done")
        self.assertAlmostEqual(s["result"]["bpm"], 72, delta=2)
        self.assertLess(took, 25)

    def test_looking_away_keeps_the_evidence(self):
        e = self.engine()
        e.act("begin", {})
        e.act("heart_start", {})
        self.measure(e, 66, 70, missing=[(11, 14)])
        self.assertEqual(e.heart.phase, "done")
        self.assertAlmostEqual(e.heart.reading.bpm, 66, delta=3)

    def test_no_pulse_gives_no_number_and_can_continue(self):
        e = self.engine()
        e.act("begin", {})
        e.act("heart_start", {})
        rng = np.random.default_rng(0)
        e.heart.hints = []
        for i in range(70 * 30):
            e.heart.feed(i / 30, face(np.array([150, 110, 95]) * (1 + rng.normal(0, .003, 3))))
        s = e.state()["heart"]
        self.assertEqual(s["phase"], "failed")
        self.assertIsNone(s["result"])
        self.assertTrue(s["why"])
        kept = e.heart.acc.seconds
        e.act("heart_more", {})
        self.assertEqual(e.heart.phase, "waiting")
        self.assertGreater(e.heart.acc.s.max_sec, kept)

    def test_waits_for_a_face(self):
        e = self.engine()
        e.act("begin", {})
        e.act("heart_start", {})
        for i in range(90):
            e.heart.feed(i / 30, None)
        self.assertEqual(e.heart.phase, "waiting")

    def test_photo_to_result_and_clear(self):
        e = self.engine()
        e.act("begin", {})
        e.act("go", {"step": "eye"})
        e.photo(eye_like()[0])
        self.assertEqual(e.state()["eye"]["phase"], "confirm")
        self.assertTrue(e.picture("outline").startswith(b"\xff\xd8"))
        e.act("eye_lamps", {})
        self.assertEqual(len(e.state()["eye"]["lamps"]), 4)
        e.act("eye_accept", {})
        s = e.state()
        self.assertEqual((s["step"], s["eye"]["outcome"]["flagged"]), ("result", True))
        self.assertIsNone(e.eye.picture)                       # pictures are dropped once used
        self.assertIsNone(e.eye.outcome.result)
        self.assertIsNone(e.picture("outline"))
        e.act("restart", {})
        self.assertIsNone(e.state()["eye"]["outcome"])

    def test_not_found_asks_for_a_box(self):
        e = self.engine()
        e.act("begin", {})
        e.act("go", {"step": "eye"})
        plain = np.clip(np.random.default_rng(0).normal(130, 60, (480, 640, 3)), 0, 255).astype(np.uint8)
        with patch("tracks.hemoglobin.finder.find", return_value=None):
            e.photo(plain)
        self.assertEqual(e.eye.phase, "draw")
        e.act("eye_box", dict(x=.3, y=.3, w=.001, h=.001))
        self.assertIn("too small", e.eye.message)

    def test_eyelid_picture_is_taken_by_itself(self):
        eye = Eye()
        with patch("tracks.hemoglobin.finder.find", return_value=None):
            for i in range(4):
                eye.look(i * .2, np.pad(eye_like(seed=i)[0], ((90, 90), (128, 128), (0, 0)), mode="edge"))
        self.assertEqual(len(eye.good), 4)

    def test_camera_reopens_when_the_step_changes(self):
        """A frame still being read for the old step must not make the app think the new one is open."""
        loop = CameraLoop()
        with patch("cv2.VideoCapture", PretendCamera):
            Thread(target=loop.run, daemon=True).start()
            for size in ((640, 480), (1920, 1080), (640, 480), (1920, 1080)):
                loop.want(Want("camera", 0, size))
                got = loop.latest(-1, 3)
                self.assertEqual(got[2].shape[:2], size[::-1])
            loop.stop()

    def test_missing_camera_is_reported(self):
        loop = CameraLoop()
        with patch("cv2.VideoCapture", type("Broken", (PretendCamera,), {"works": False})):
            Thread(target=loop.run, daemon=True).start()
            loop.want(Want("camera"))
            time.sleep(.4)
            self.assertEqual(loop.status, "unavailable")
            loop.stop()

    def test_phone_that_joins_later_can_be_chosen(self):
        """The iPhone is not there when the app starts. It must still become a choice, under its own id."""
        mac, phone, opened = Device("M", "Mac camera"), Device("P", "Phone camera"), []
        there = [mac]

        class Numbered(PretendCamera):
            def __init__(self, number):
                super().__init__(number)
                opened.append(there[number].name)

        e = self.engine()
        note = {}

        def person():
            try:
                while e.camera.devices is None:
                    time.sleep(.01)
                e.act("begin", {})
                e.camera.latest(-1, 3)
                e.act("switch_camera", {})
                note["alone"] = e.state()["camera"]
                there.insert(0, phone)                       # joins, and pushes the Mac's own camera to number 1
                time.sleep(1.2)
                note["joined"] = e.state()["camera"]
                e.act("switch_camera", {})
                e.camera.latest(-1, 3)
                note["phone"] = e.state()["camera"]
                e.act("switch_camera", {})
                e.camera.latest(-1, 3)
                note["back"] = e.state()["camera"]
            finally:
                e.camera.stop()

        with patch("cv2.VideoCapture", Numbered), patch("app.devices.refresh") as refresh, patch("app.devices.cameras", lambda: list(there)):
            Thread(target=person, daemon=True).start()
            e.camera.run()                                   # tests run on the main thread, like the app
        self.assertTrue(refresh.called)
        self.assertEqual(opened, ["Mac camera", "Phone camera", "Mac camera"])
        self.assertTrue(note["alone"]["alone"])
        self.assertEqual(note["alone"]["status"], "on")      # asking for nothing must not interrupt the picture
        self.assertEqual((note["joined"]["other"], note["joined"]["alone"]), ("Phone camera", False))
        self.assertEqual((note["phone"]["name"], note["phone"]["status"]), ("Phone camera", "on"))
        self.assertEqual(note["back"]["name"], "Mac camera")

    def test_phone_that_leaves_is_reported(self):
        there = [Device("M", "Mac camera"), Device("P", "Phone camera")]

        class Leaving(PretendCamera):
            def read(self):
                time.sleep(.01)
                return (True, np.zeros((480, 640, 3), np.uint8)) if len(there) > 1 else (False, None)

        loop = CameraLoop()

        def person():
            loop.want(Want("camera", device="P"))
            loop.latest(-1, 3)
            there.pop()
            for _ in range(40):
                time.sleep(.05)
                if loop.status == "unavailable":
                    break
            loop.stop()

        with patch("cv2.VideoCapture", Leaving), patch("app.devices.refresh"), patch("app.devices.cameras", lambda: list(there)), patch("app.camera.GONE_SEC", .3):
            Thread(target=person, daemon=True).start()
            loop.run()
        self.assertEqual(loop.status, "unavailable")

    def test_server_locks(self):
        e = self.engine()
        server, url = make_server(e)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        base, key = url.split("/?k=")

        def code(path, data=None, **headers):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, data, headers), timeout=5) as r:
                    return r.status
            except urllib.error.HTTPError as err:
                return err.code
        self.assertEqual(code("/state"), 403)
        self.assertEqual(code("/state", **{"X-Key": key}), 200)
        self.assertEqual(code("/state", **{"X-Key": key, "Host": "evil.example"}), 403)
        self.assertEqual(code(f"/act?k={key}", b"{}"), 403)     # the key in the address is not enough to act
        self.assertEqual(code("/act", json.dumps({"action": "begin"}).encode(), **{"X-Key": key}), 200)
        self.assertEqual(code("/act", json.dumps({"action": "nonsense"}).encode(), **{"X-Key": key}), 400)
        self.assertEqual(code("/photo", b"not a photo", **{"X-Key": key}), 200)
        self.assertIn("could not be opened", e.eye.message)
        self.assertEqual(code("/../app/engine.py", **{"X-Key": key}), 404)

    def test_trace_and_replay(self):
        from eval.live_trace import LiveTrace
        from eval.replay import Core, region_results
        with TemporaryDirectory() as tmp, patch('eval.trace_cache.OUT', Path(tmp)), patch('eval.replay.CACHE', Path(tmp)):
            trace = LiveTrace()
            trace.add(np.zeros((20, 20, 3), np.uint8), None, 0)
            rois = MagicMock()
            rois.polygons = {"forehead": np.array([[1, 1], [1, 10], [10, 10], [10, 1]], np.int32)}
            for i in range(1, 340):
                trace.add(np.full((20, 20, 3), [90, 110 + int(5*np.sin(i/4)), 150], np.uint8), rois, i/30)
            trace.save()
            with np.load(trace.path) as tr:
                self.assertEqual(tr['forehead_skin'].shape, (340, 3))
                self.assertEqual(tr['motion_px'][-1], 0)
                self.assertTrue(all(tr[k].ndim <= 2 for k in tr.files))
            rr = region_results('live', trace.path.stem.split('__')[1], Core())
            self.assertTrue(len(rr['t']))


if __name__ == '__main__':
    unittest.main()
