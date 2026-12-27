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
from tracks.hemoglobin import finder
from tracks.hemoglobin.pallor import PallorModel

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "1035_before"                  # recorded example: MCD-rPPG (CC BY 4.0), a tuning recording, not a test one
WINDOWED = ("Google Chrome", "Brave Browser", "Microsoft Edge", "Chromium")  # can open a page without tabs


def load_example():
    """A loader for the recorded example, or None if the study data isn't on this computer."""
    video = ROOT / "data" / "mcd_rppg" / "video" / f"{EXAMPLE.split('_')[0]}_FullHDwebcam_{EXAMPLE.split('_')[1]}.avi"
    if not video.exists():
        return None
    from eval.datasets.mcd import MCD
    return lambda: MCD().load(EXAMPLE)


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
    ap.add_argument("--recording", action="store_true", help="also offer a recorded study video, for showing heart rate without a camera")
    args = ap.parse_args()
    try:
        model = PallorModel.load()
        if not finder.available():
            raise ValueError("the eyelid finder is missing. Make it with: python -m eval.eyelid_finder")
    except (OSError, ValueError, TypeError) as exc:
        model = None
        print(f"Eyelid check is off: {exc}")
    engine = Engine(model, DEFAULT_MODEL_PATH, load_example() if args.recording else None)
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
