"""Camera-free offline rehearsal with separate, unrelated study inputs. No images are saved."""
from pathlib import Path

from app.screener import HRMeasurer, check_photo_file, hr_text, result_screen
from eval.datasets.ubfc import UBFC
from tracks.hemoglobin.model import AnemiaModel


def main():
    dataset = UBFC()
    ids = dataset.subject_ids()
    folder = Path(__file__).resolve().parents[1] / 'data/eyes_defy/India/1'
    photo = next(folder.glob('*.jpg'), None)
    if not ids or photo is None:
        raise SystemExit("Rehearsal requires one complete local UBFC recording and Eyes-defy India folder 1.")
    rec = dataset.load(ids[0])
    model = AnemiaModel.load()
    print("Offline rehearsal with two unrelated study inputs. No participant result is saved.")
    hr = HRMeasurer()
    try:
        for t, frame in rec.frames():
            if hr.add(frame, t) >= 1:
                break
        else:
            raise SystemExit("Recording ended before 30 seconds.")
        m = hr.result()
    finally:
        hr.close()
    print(f"Recorded pulse: {hr_text(m)[0]} (reference {rec.reference_hr(0, t):.1f} BPM)")
    eye = check_photo_file(str(photo), model)
    if not eye.ok:
        raise SystemExit(f"Eye image rejected: {eye.reason}")
    eye.source = eye.preview = eye.lamp_preview = None
    result_screen(m, eye)
    print("Separate eye input:", eye.light or "processed", "| Result screen rendered.")


if __name__ == "__main__":
    main()
