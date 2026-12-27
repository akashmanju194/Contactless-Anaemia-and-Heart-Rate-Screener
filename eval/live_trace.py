"""Opt-in colour/motion logging and offline replay. No frames or facial coordinates are stored."""
import argparse
from datetime import datetime

import cv2
import numpy as np

from eval.trace_cache import trace_path
from tracks.heart_rate.roi import _pixels_in_polygon, _plain_mean, _skin_mean


class LiveTrace:
    def __init__(self):
        self.path = trace_path("live", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        self.cols = {"t": [], "motion_px": []}
        self.previous = None

    def add(self, frame, rois, t):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.cols["t"].append(t)
        polygons = rois.polygons if rois else {}
        center = polygons["forehead"].mean(axis=0) if "forehead" in polygons else None
        motion = np.nan if center is None or self.previous is None else np.linalg.norm(center - self.previous)
        self.previous = center
        self.cols["motion_px"].append(motion)
        for region in ("forehead", "left_cheek", "right_cheek", "face"):
            px = _pixels_in_polygon(rgb, polygons[region]) if region in polygons else None
            for kind, fn in (("skin", _skin_mean), ("plain", _plain_mean)):
                mean, count = fn(px) if px is not None else (np.full(3, np.nan), 0)
                self.cols.setdefault(f"{region}_{kind}", []).append(mean)
                self.cols.setdefault(f"{region}_n_{kind}", []).append(count)

    def save(self):
        if self.cols["t"]:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("xb") as f:
                np.savez_compressed(f, **self.cols)
            print(f"Replay with python -m eval.live_trace {self.path.stem.removeprefix('live__')}")


def main():
    from eval.replay import ALL_REGIONS, Core, Policy, apply_policy, region_results
    from tracks.heart_rate.measurement import combine

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("id")
    ap.add_argument("--window", type=float, choices=(10, 15, 20), default=10)
    ap.add_argument("--skin", action="store_true")
    ap.add_argument("--method", choices=("pos", "chrom"), default="pos")
    args = ap.parse_args()
    if not args.id.replace("_", "").isdigit() or not trace_path("live", args.id).is_file():
        ap.error("Use the recording ID printed after quitting the live view.")
    rr = region_results("live", args.id, Core(args.method, args.window, args.skin))
    bpm, ok = apply_policy(rr, Policy(regions=ALL_REGIONS, agreement=True))
    if float(rr['t_end']) < 30:
        print("No complete 30-second measurement.")
    for start in range(0, int(rr["t_end"]) - 29, 30):
        use = (rr["t"] >= start) & (rr["t"] < start + 30)
        m = combine(bpm[use], ok[use])
        shown = f"{m.bpm:.0f} BPM" if m.confidence in ("medium", "high") else "retry"
        print(f"{start}-{start + 30}s  {shown}  confidence {m.confidence}")


if __name__ == "__main__":
    main()
