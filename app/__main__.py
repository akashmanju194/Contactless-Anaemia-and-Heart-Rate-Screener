"""Start the screener:  python -m app   (or double-click Start Screener.command)

Opens the interface in its own window. Everything runs on this computer; nothing is uploaded or saved.
The camera needs macOS permission for Terminal, so start it from Terminal or the .command file.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from app.engine import Engine
from app.server import make_server
from tracks.heart_rate.roi import DEFAULT_MODEL_PATH
from tracks.hemoglobin.model import AnemiaModel

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "1035_before"                  # recorded example: MCD-rPPG (CC BY 4.0), a tuning recording, not a test one
STUDY_PHOTO = ROOT / "data" / "conjunctiva_seg" / "Images" / "420.png"      # Rahman et al. (CC BY 4.0)
WINDOWED = ("Google Chrome", "Brave Browser", "Microsoft Edge", "Chromium")  # can open a page without tabs


def load_example():
    """A loader for the recorded example, or None if the study data isn't on this computer."""
    video = ROOT / "data" / "mcd_rppg" / "video" / f"{EXAMPLE.split('_')[0]}_FullHDwebcam_{EXAMPLE.split('_')[1]}.avi"
    if not video.exists():
        return None
    from eval.datasets.mcd import MCD
    return lambda: MCD().load(EXAMPLE)


def load_study_photo():
    if not STUDY_PHOTO.exists():
        return None
    from tracks.hemoglobin import eyelid
    return lambda: eyelid.read_photo(STUDY_PHOTO)


def open_window(url: str) -> None:
    if sys.platform == "darwin":
        for name in WINDOWED:
            if any((base / f"{name}.app").exists() for base in (Path("/Applications"), Path.home() / "Applications")):
                if subprocess.run(["open", "-na", name, "--args", f"--app={url}", "--window-size=1440,900"]).returncode == 0:
                    return
    webbrowser.open(url)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0, help="fixed port (default: any free one)")
    ap.add_argument("--no-window", action="store_true", help="only print the address")
    args = ap.parse_args()
    try:
        model = AnemiaModel.load()
    except (OSError, ValueError, KeyError) as exc:
        model = None
        print(f"Eyelid check is off: {exc}")
    engine = Engine(model, DEFAULT_MODEL_PATH, load_example(), load_study_photo())
    server, url = make_server(engine, args.port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    engine.start()
    print(f"\nScreener is running. If no window opened, go to:\n  {url}\n\nTo stop it, close this Terminal window or press Control-C.\n", flush=True)
    if not args.no_window:
        open_window(url)
    try:
        engine.camera.run()                  # macOS wants the camera on the main thread
    except KeyboardInterrupt:
        pass
    finally:
        engine.closing = True
        server.shutdown()


if __name__ == "__main__":
    main()
