"""Does the app's light check stop changed answers? Re-light the Eyes-defy photos and count answers that flip.

    python -m eval.light_test

Each photo's colours are multiplied by simple gains (warm, green, cool, brighter). "Flipped" = the
classification differs from the original photo's, although the person is the same.
These are the photos the model and the limits came from, so real phone photos may do worse.
"""

from __future__ import annotations

import cv2
import numpy as np

from eval.datasets import eyes_defy
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.model import AnemiaModel, features, unstable_exposure

LIGHTS = {"original": (1, 1, 1), "slightly warm": (.85, 1, 1.05), "warm": (.7, 1, 1.1), "very warm": (.55, .95, 1.15),
          "greenish": (.95, 1.1, .95), "green": (.85, 1.15, .9), "cool": (1.1, 1, .9),
          "bright x1.3": (1.3,) * 3, "bright x1.6": (1.6,) * 3, "dim x0.7": (.7,) * 3}          # gains for B, G, R


def main() -> None:
    model = AnemiaModel.load()
    recs = eyes_defy.load("india", held_out_ok=True, purpose="light-check test (training data)")[0]
    recs += eyes_defy.load("italy")[0]
    photos = [eyelid.to_work_size(cv2.imread(str(r.photo), cv2.IMREAD_REDUCED_COLOR_4)) for r in recs]
    flag = lambda r: model.probability(features(r.image, r.mask)) >= model.threshold
    before = [flag(eyelid.analyse(p, check_quality=False)) for p in photos]
    print("# Lighting stress test of the installed model\n")
    print(f"Simulated colour changes on {len(photos)} India and Italy training images. "
          "Counts describe consistency with the unmodified prediction, not correctness. "
          "The baseline uses the whole image with quality checks off. The app can select a different crop even on the original. "
          "Stable means the decision survived both 15% exposure probes after the colour check.\n")
    print("| light | eyelid found | answer flips, no light check | passes light check | flips that get through | stable | stable flips |")
    print("|---|---|---|---|---|---|---|")
    for name, gain in LIGHTS.items():
        found = flips = passed = through = stable = remaining = 0
        for p, b in zip(photos, before):
            r = eyelid.analyse(np.clip(p * np.array(gain), 0, 255).astype(np.uint8))
            if not r.ok:
                continue
            decision = flag(r)
            flipped = decision != b
            ok = not model.colour_problem(features(r.image, r.mask), r.image, r.mask)
            if ok and not unstable_exposure(model, r.image, r.mask, decision):
                stable += 1
                remaining += flipped
            found, flips, passed, through = found + 1, flips + flipped, passed + ok, through + (ok and flipped)
        print(f"| {name} | {found} | {flips} | {passed} | {through} | {stable} | {remaining} |")


if __name__ == "__main__":
    main()
