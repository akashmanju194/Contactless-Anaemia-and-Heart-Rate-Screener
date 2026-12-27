"""Local-only session start and native photo selection."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def choose_photo():
    if sys.platform == 'darwin':
        script = ('choose file with prompt "Choose an eyelid photo" '
                  'of type {"public.jpeg", "public.png"}')
        proc = subprocess.run(['osascript', '-e', 'POSIX path of (' + script + ')'],
                              capture_output=True, text=True)
        if proc.returncode and '-128' not in proc.stderr:
            raise RuntimeError("Picker unavailable. Restart with --photo FILE.")
        return proc.stdout.rstrip('\n') or None
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
    except ImportError as exc:
        raise RuntimeError("Picker unavailable. Restart with --photo FILE.") from exc
    root = tk.Tk()
    try:
        root.withdraw()
        return askopenfilename(filetypes=[("Photo", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]) or None
    finally:
        root.destroy()


def welcome(args, message=''):
    img = np.full((520, 860, 3), (37, 29, 19), np.uint8)
    accent = (192, 222, 104)
    def line(y, s, size=.62, colour=(239, 239, 234), weight=1):
        cv2.putText(img, s, (42, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)
    line(53, 'RESEARCH DEMO    /    LOCAL PROCESSING', .55, accent, 2)
    line(118, 'Contactless screening', 1.2, weight=2)
    line(173, 'Experimental results can be wrong. Do not use them for medical decisions.')
    line(207, 'Use only your own image or one you have permission to use.')
    line(241, 'The app saves no images or results. Existing files stay on your device.')
    line(300, 'By continuing, you agree to this session.', .66, accent)
    action = 'Start heart rate' if args.only == 'hr' else 'Start eyelid check' if args.only else 'Start both steps'
    camera = args.only != 'eyelid' or not args.photo
    line(353, 'SPACE    ' + action + (' with camera' if camera else ' with selected file'), .72, weight=2)
    if args.only != 'hr':
        line(394, 'O           Open an eyelid photo only (no camera)', .66)
    line(436, 'Q           Quit')
    line(486, message, .53, (100, 186, 255))
    return img


def consent(win, args, message=''):
    while True:
        cv2.imshow(win, welcome(args, message))
        key = cv2.waitKey(40) & 255
        if key in (27, ord('q')) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if key == ord('o') and args.only != 'hr':
            try:
                path = choose_photo()
            except RuntimeError as error:
                message = str(error)
                continue
            if path:
                args.only, args.photo = 'eyelid', path
                return True
        if key == ord(' '):
            if args.only != 'eyelid' and not Path(args.model).is_file():
                message = 'Face model missing. Run scripts/get_model.sh or open a photo.'
                continue
            return True
