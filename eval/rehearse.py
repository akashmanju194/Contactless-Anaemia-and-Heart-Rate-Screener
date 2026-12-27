"""Check the whole calculation without a camera or window:  python -m eval.rehearse

A recorded study video goes through the app's heart-rate step, and an unrelated study photo through its
eyelid step. Two different people, so never present them as one participant. Nothing is saved.
"""
from app.__main__ import ROOT, load_example
from app.checks import check_picture
from tracks.heart_rate.accumulate import PulseAccumulator
from tracks.heart_rate.roi import FaceROITracker
from tracks.hemoglobin import eyelid
from tracks.hemoglobin.pallor import PallorModel

STUDY_PHOTO = ROOT / "data" / "conjunctiva_seg" / "Images" / "420.png"      # Rahman et al. (CC BY 4.0)


def main():
    example = load_example()
    if example is None or not STUDY_PHOTO.exists():
        raise SystemExit("Needs data/mcd_rppg and data/conjunctiva_seg on this computer.")
    rec, acc, last, done = example(), PulseAccumulator(), 0.0, None
    with FaceROITracker(skin_filter=False, face_region=True) as tracker:
        for t, frame in rec.frames():
            rois = tracker.process(frame, int(t * 1000))
            if rois is not None:
                acc.add(t, {"all": rois.mean_rgb, "face": rois.roi_rgb["face"]})
            if t - last >= 1.0:
                last, done = t, acc.check()
                if done:
                    break
    if done is None or done.bpm is None:
        raise SystemExit("No heart rate from the recorded video.")
    print(f"Recorded pulse: {done.bpm:.0f} ({done.confidence}) after {last:.0f} s; finger sensor {rec.reference_hr(0, last):.0f}")
    model = PallorModel.load()
    eye = check_picture(eyelid.read_photo(STUDY_PHOTO), model)
    if not eye.ok:
        raise SystemExit(f"Study photo rejected: {eye.reason}")
    print(f"Separate eyelid photo: {model.answer([eye.redness])} (redness {eye.redness:.2f}; pale below {model.pale:.2f}, fine from {model.fine:.2f})")


if __name__ == "__main__":
    main()
