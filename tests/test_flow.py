"""Exercise the interactive application without camera permissions, network or saved media."""
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock

import numpy as np

from app import screener
from tests.test_screener import dummy_model, eye_like


class Flow(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(only=None, photo=None, camera=0, model=__file__, stability=False)
        def mock(name, **kw):
            p = patch(name, **kw)
            self.addCleanup(p.stop)
            return p.start()
        for attr in ('imshow', 'namedWindow', 'destroyAllWindows', 'setMouseCallback'):
            mock('cv2.' + attr)
        mock('cv2.getWindowProperty', return_value=1)
        self.keys = mock('cv2.waitKey')
        self.camera = mock('cv2.VideoCapture')
        self.choose = mock('app.start.choose_photo')
        self.another = mock('app.screener.choose_photo')
        self.photo = mock('app.screener.eyelid.read_photo', return_value=eye_like()[0])
        self.screen = mock('app.screener.result_screen', wraps=screener.result_screen)
        mock('app.screener.AnemiaModel.load', return_value=dummy_model())

    def play(self, keys):
        self.keys.side_effect = [ord(k) for k in keys]
        screener.run(self.args)

    def test_cancel_before_camera(self):
        self.choose.return_value = None
        self.play('oq')
        self.camera.assert_not_called()
        self.photo.assert_not_called()

    def test_repeat_and_restart(self):
        self.choose.return_value = "first.jpg"
        self.another.side_effect = [None, "second.png"]
        self.play("o ll .oo  .rq")
        self.camera.assert_not_called()
        self.assertEqual([c.args[0] for c in self.photo.call_args_list], ["first.jpg", "second.png"])
        self.assertEqual(len({id(c.args[1]) for c in self.screen.call_args_list}), 2)
        self.assertIsNone(self.args.photo)
        for call in self.screen.call_args_list:
            eye = call.args[1]
            self.assertIsNone(eye.lamp_preview)
            self.assertIsNone(eye.source)
            self.assertIsNone(eye.preview)

    def test_camera_fallback(self):
        self.camera.return_value.isOpened.return_value = False
        self.choose.return_value = "fallback.jpg"
        self.play(" o  .q")
        self.camera.return_value.read.assert_not_called()
        self.screen.assert_called_once()

    def test_webcam_burst(self):
        self.camera.return_value.release.side_effect = lambda: setattr(self.camera.return_value.isOpened, "return_value", False)
        self.camera.return_value.read.return_value = (True, np.tile(eye_like()[0], (2, 2, 1)))
        with patch("app.screener.guide_box", return_value=(0, 0, 512, 360)):
            self.play(" s " + "." * screener.BURST_FRAMES + " .q")
        self.screen.assert_called_once()
        self.camera.return_value.release.assert_called_once()

    def test_probe_suppresses_unstable_score(self):
        m = dummy_model()
        with patch.object(m, "probability", side_effect=[.8, .1]):
            eye = screener.check_eyelid([eye_like()[0]], m, stability=True)
        self.assertIsNone(eye.at_risk)
        self.assertIsNone(eye.probability)
        self.assertIn("retake", screener.advice(eye)[0])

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
