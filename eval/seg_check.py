"""Part C: conjunctiva segmentation check (Eye Conjunctiva Segmentation Dataset).

    python -m eval.seg_check [--figures 4]

Rahman, Faruk, Ullah, Alam, Sadman, "Eye Conjunctiva Segmentation Dataset",
Mendeley Data v1 (2023), doi:10.17632/yxwjgcndg2.1, CC BY 4.0.
547 phone photos (~4032x3024) with conjunctiva masks from two annotators.

1. Annotator agreement: Dice and IoU between annotator 1 and 2 (full res).
     Dice = 2|A and B| / (|A| + |B|)     IoU = |A and B| / |A or B|
2. One classical colour-threshold segmentation (no learning), fixed in
   advance, nothing tuned:
     - region: a box around the lower eyelid. Here it is the annotated
       region's bounding box padded by 25% per side, standing in for the box
       the live app will get from face landmarks (M4).
     - inside the box: CIELAB a* (red-green axis); Otsu threshold
       (picks the cut that best splits the a* histogram in two)
     - clean up: open 5x5, close 9x9, keep the largest blob, fill holes
   Scored against each annotator. Computed at 1/4 resolution (~1008x756).
   Baseline: call the whole box conjunctiva.
3. A few overlay figures -> results/figures/ (gitignored: real people's eyes).

Outputs: results/seg_check.csv (summary), results/seg_check.md;
per-image scores in eval/logs/seg_check_per_image.csv (local).
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "conjunctiva_seg"
SCALE = 0.25
PAD = 0.25


def read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return (m.max(axis=2) if m.ndim == 3 else m) > 0


def dice_iou(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(a, b).sum()
    sa, sb = a.sum(), b.sum()
    union = sa + sb - inter
    if sa + sb == 0:
        return 1.0, 1.0
    return 2 * inter / (sa + sb), inter / union if union else 1.0


def eyelid_box(mask: np.ndarray, pad: float = PAD) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dy, dx = int((y1 - y0) * pad), int((x1 - x0) * pad)
    h, w = mask.shape
    return max(0, y0 - dy), min(h, y1 + dy), max(0, x0 - dx), min(w, x1 + dx)


def segment_threshold(img_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Classical a* Otsu segmentation inside the eyelid box."""
    y0, y1, x0, x1 = box
    crop = img_bgr[y0:y1, x0:x1]
    a = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[..., 1]          # 8-bit a*, 128 = neutral
    _, m = cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    filled = m.copy()                                            # fill holes (glare spots)
    ff = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(filled, ff, (0, 0), 1) if m[0, 0] == 0 else None
    m = m | (1 - filled) if m[0, 0] == 0 else m
    out = np.zeros(img_bgr.shape[:2], bool)
    out[y0:y1, x0:x1] = m.astype(bool)
    return out


def score_one(name: str) -> dict:
    img = cv2.imread(str(DATA / "Images" / name))
    a1, a2 = read_mask(DATA / "Masks Annotator 1" / name), read_mask(DATA / "Masks Annotator 2" / name)
    d_ann, i_ann = dice_iou(a1, a2)
    inter = np.logical_and(a1, a2).sum()
    a1_in_a2, area_ratio = inter / max(a1.sum(), 1), a2.sum() / max(a1.sum(), 1)
    size = (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    s1 = cv2.resize(a1.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    s2 = cv2.resize(a2.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    box = eyelid_box(s1 | s2)
    pred = segment_threshold(small, box)
    boxmask = np.zeros_like(pred)
    boxmask[box[0]:box[1], box[2]:box[3]] = True
    d1, i1 = dice_iou(pred, s1)
    d2, i2 = dice_iou(pred, s2)
    db, ib = dice_iou(boxmask, s1)
    return dict(image=name, area_pct=round(100 * a1.mean(), 2), dice_annotators=d_ann, iou_annotators=i_ann,
                a1_inside_a2=a1_in_a2, area_a2_over_a1=area_ratio,
                dice_method_a1=d1, iou_method_a1=i1, dice_method_a2=d2, iou_method_a2=i2,
                dice_box_a1=db, iou_box_a1=ib, pred_area_ratio=pred.sum() / max(s1.sum(), 1))


def save_figure(name: str, out: Path) -> None:
    img = cv2.imread(str(DATA / "Images" / name))
    size = (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    s1 = cv2.resize(read_mask(DATA / "Masks Annotator 1" / name).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    s2 = cv2.resize(read_mask(DATA / "Masks Annotator 2" / name).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    box = eyelid_box((s1 | s2).astype(bool))
    pred = segment_threshold(small, box).astype(np.uint8)
    vis = small.copy()
    cv2.rectangle(vis, (box[2], box[0]), (box[3], box[1]), (255, 255, 0), 2)
    for m, col in ((s1, (0, 255, 0)), (pred, (0, 0, 255))):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, col, 2)
    y0, y1, x0, x1 = box
    crop_l = vis[y0:y1, x0:x1]
    before = small[y0:y1, x0:x1]
    h = 300
    rs = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    panel = np.hstack([rs(before), rs(crop_l)])
    cv2.putText(panel, "before | green=annotator 1, red=threshold method", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out / f"seg_{Path(name).stem}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])


def stats(x) -> dict:
    x = np.asarray(x, float)
    return dict(mean=x.mean(), median=np.median(x), p10=np.percentile(x, 10), min=x.min(),
                pct_ge_0_8=100 * (x >= 0.8).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    names = sorted(os.listdir(DATA / "Images"), key=lambda n: int(Path(n).stem) if Path(n).stem.isdigit() else n)
    with ProcessPoolExecutor(args.workers) as ex:
        per = list(ex.map(score_one, names, chunksize=4))
    print(f"scored {len(per)} images")

    logs = ROOT / "eval" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "seg_check_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in per)

    comparisons = [
        ("annotator 1 vs annotator 2 (full res)", "dice_annotators", "iou_annotators"),
        ("threshold method vs annotator 1", "dice_method_a1", "iou_method_a1"),
        ("threshold method vs annotator 2", "dice_method_a2", "iou_method_a2"),
        ("baseline: whole eyelid box vs annotator 1", "dice_box_a1", "iou_box_a1"),
    ]
    summary = []
    for label, dk, ik in comparisons:
        d, i = stats([r[dk] for r in per]), stats([r[ik] for r in per])
        summary.append(dict(comparison=label, n=len(per), **{f"dice_{k}": round(v, 3) for k, v in d.items()},
                            **{f"iou_{k}": round(v, 3) for k, v in i.items()}))
    res = ROOT / "results"
    with (res / "seg_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    ratio = np.array([r["pred_area_ratio"] for r in per])
    inside = np.array([r["a1_inside_a2"] for r in per]); a21 = np.array([r["area_a2_over_a1"] for r in per])
    worst = sorted(per, key=lambda r: r["dice_method_a1"])[:5]
    md = ["# Part C — conjunctiva segmentation check", "",
          f"Eye Conjunctiva Segmentation Dataset (Rahman et al. 2023, CC BY 4.0): {len(per)} images, 2 annotators. "
          "Method fixed in advance, nothing tuned: a* (redness) Otsu threshold inside a box around the eyelid "
          f"(annotated region padded {int(PAD * 100)}% per side), open/close, largest blob, fill holes; "
          f"scored at {SCALE:g}× resolution.", "",
          "| comparison | Dice mean | Dice median | Dice p10 | Dice min | % images Dice ≥ 0.8 | IoU mean | IoU median |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {s['comparison']} | {s['dice_mean']:.3f} | {s['dice_median']:.3f} | {s['dice_p10']:.3f} | {s['dice_min']:.3f} | "
           f"{s['dice_pct_ge_0_8']:.1f} | {s['iou_mean']:.3f} | {s['iou_median']:.3f} |" for s in summary]
    md += ["", f"**Why the annotators differ:** the disagreement is systematic, not noise. A median {100 * np.median(inside):.1f}% "
           f"of annotator 1's region lies inside annotator 2's, but annotator 2 marks {np.median(a21):.2f}× the area "
           f"(median; > 1 in {100 * (a21 > 1).mean():.0f}% of images): annotator 2 draws a wider boundary. A containment "
           "measure (like the dataset page's ~99.9% 'intersection') hides this; Dice does not. "
           f"Conjunctiva covers a median {np.median([r['area_pct'] for r in per]):.2f}% of each photo."]
    md += ["", f"Predicted / annotated area: median {np.median(ratio):.2f} "
           f"(< 1 = method finds too little; > 1 = it spills onto skin/sclera). "
           f"Too small (< 0.5) in {100 * (ratio < 0.5).mean():.0f}% of images, too big (> 1.5) in {100 * (ratio > 1.5).mean():.0f}%.",
           "", "Worst 5 (Dice vs annotator 1): " + ", ".join(f"{r['image']} ({r['dice_method_a1']:.2f}, area ratio "
                                                            f"{r['pred_area_ratio']:.2f})" for r in worst)]
    (res / "seg_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    if args.figures:
        figs = res / "figures"
        figs.mkdir(exist_ok=True)
        order = sorted(per, key=lambda r: r["dice_method_a1"])
        picks = [order[-1], order[len(order) // 2], order[len(order) // 10], order[0]][: args.figures]
        for r in picks:
            save_figure(r["image"], figs)
        print(f"figures (local only, gitignored): {[f'results/figures/seg_{Path(r['image']).stem}.jpg' for r in picks]}")


if __name__ == "__main__":
    main()
