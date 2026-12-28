"""Which cameras this Mac has right now, by name, without opening any of them.

macOS tells a program about a new camera (an iPhone, say) through messages to its main thread. A Python
program that never reads them keeps the list it had when it first looked, so a phone that joins later stays
invisible. refresh() reads the messages. Everything here must be called from the main thread.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Device:
    id: str
    name: str


@lru_cache(maxsize=1)
def _mac():
    """The few system calls needed, or None where they don't exist (Windows, Linux)."""
    if sys.platform != "darwin":
        return None
    try:
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        ptr = ctypes.c_void_p
        for f, res, args in ((objc.objc_getClass, ptr, [ctypes.c_char_p]), (objc.sel_registerName, ptr, [ctypes.c_char_p]),
                             (objc.objc_autoreleasePoolPush, ptr, []), (objc.objc_autoreleasePoolPop, None, [ptr]),
                             (cf.CFRunLoopRunInMode, ctypes.c_int32, [ptr, ctypes.c_double, ctypes.c_bool])):
            f.restype, f.argtypes = res, args
        return objc, cf, ptr.in_dll(cf, "kCFRunLoopDefaultMode")
    except (OSError, AttributeError, TypeError, ValueError):
        return None


def _send(objc, target, name: str, *args, res=ctypes.c_void_p, kinds=()):
    call = ctypes.CFUNCTYPE(res, ctypes.c_void_p, ctypes.c_void_p, *kinds)(("objc_msgSend", objc))
    return call(target, objc.sel_registerName(name.encode()), *args)


def refresh() -> None:
    """Let macOS deliver what is waiting. Returns at once when there is nothing."""
    mac = _mac()
    if mac:
        objc, cf, mode = mac
        pool = objc.objc_autoreleasePoolPush()
        for _ in range(20):
            if cf.CFRunLoopRunInMode(mode, 0.0, True) != 4:          # 4: handled one message, there may be more
                break
        objc.objc_autoreleasePoolPop(pool)


def cameras() -> list[Device] | None:
    """In the order OpenCV numbers them (sorted by id), or None if this system can't say."""
    mac = _mac()
    if not mac:
        return None
    objc = mac[0]
    pool = objc.objc_autoreleasePoolPush()
    try:
        text = lambda s: (_send(objc, s, "UTF8String", res=ctypes.c_char_p) or b"").decode("utf-8", "replace")
        found = []
        for kind in (b"vide", b"muxx"):                               # AVMediaTypeVideo, AVMediaTypeMuxed, as OpenCV asks
            media = _send(objc, objc.objc_getClass(b"NSString"), "stringWithUTF8String:", kind, kinds=(ctypes.c_char_p,))
            some = _send(objc, objc.objc_getClass(b"AVCaptureDevice"), "devicesWithMediaType:", media, kinds=(ctypes.c_void_p,))
            for i in range(_send(objc, some, "count", res=ctypes.c_ulong) if some else 0):
                d = _send(objc, some, "objectAtIndex:", i, kinds=(ctypes.c_ulong,))
                found.append(Device(text(_send(objc, d, "uniqueID")), text(_send(objc, d, "localizedName"))))
        return sorted(found, key=lambda d: d.id)
    finally:
        objc.objc_autoreleasePoolPop(pool)
