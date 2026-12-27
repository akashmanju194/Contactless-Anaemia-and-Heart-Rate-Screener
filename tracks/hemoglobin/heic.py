"""iPhone HEIC photo -> JPEG, in memory, with the decoder built into macOS (no extra package, no file)."""

from __future__ import annotations

import ctypes
import sys
from ctypes import c_char_p, c_long, c_size_t, c_uint32, c_void_p


def to_jpeg(data: bytes) -> bytes | None:
    """None if this isn't a Mac or the photo can't be read. Colour profile and rotation are kept."""
    if sys.platform != "darwin":
        return None
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    io = ctypes.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")

    def f(lib, name, result, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
        return fn
    release = f(cf, "CFRelease", None, c_void_p)
    held = []

    def hold(ref):
        if ref:
            held.append(ref)
        return ref
    try:
        src_data = hold(f(cf, "CFDataCreate", c_void_p, c_void_p, c_char_p, c_long)(None, data, len(data)))
        source = src_data and hold(f(io, "CGImageSourceCreateWithData", c_void_p, c_void_p, c_void_p)(src_data, None))
        if not source or not f(io, "CGImageSourceGetCount", c_size_t, c_void_p)(source):
            return None
        kind = hold(f(cf, "CFStringCreateWithCString", c_void_p, c_void_p, c_char_p, c_uint32)(None, b"public.jpeg", 0x08000100))
        out = hold(f(cf, "CFDataCreateMutable", c_void_p, c_void_p, c_long)(None, 0))
        dest = hold(f(io, "CGImageDestinationCreateWithData", c_void_p, c_void_p, c_void_p, c_size_t, c_void_p)(out, kind, 1, None))
        if not dest:
            return None
        f(io, "CGImageDestinationAddImageFromSource", None, c_void_p, c_void_p, c_size_t, c_void_p)(dest, source, 0, None)
        if not f(io, "CGImageDestinationFinalize", ctypes.c_bool, c_void_p)(dest):
            return None
        n = f(cf, "CFDataGetLength", c_long, c_void_p)(out)
        return ctypes.string_at(f(cf, "CFDataGetBytePtr", c_void_p, c_void_p)(out), n)
    finally:
        for ref in reversed(held):
            release(ref)
