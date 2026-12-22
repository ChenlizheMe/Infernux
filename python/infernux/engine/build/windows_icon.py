"""Brand the staged Windows Player host before the package audit."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from io import BytesIO
import struct


def _icon_resources(path):
    from PIL import Image, ImageOps

    # Match the seven image IDs and IDI_INFERNUX_PLAYER group in the
    # precompiled host. A zero dimension in an ICO header means 256.
    sizes = (16, 24, 32, 48, 64, 128, 256)
    with Image.open(path) as source:
        tile = ImageOps.pad(source.convert("RGBA"), (256, 256), Image.Resampling.LANCZOS)
    group = bytearray(struct.pack("<HHH", 0, 1, len(sizes)))
    for index, size in enumerate(sizes, 1):
        buffer = BytesIO()
        tile.resize((size, size), Image.Resampling.LANCZOS).save(buffer, "PNG")
        data = buffer.getvalue()
        side = size % 256
        group.extend(struct.pack("<BBBBHHIH", side, side, 0, 0, 1, 32, len(data), index))
        yield 3, index, data  # RT_ICON
    yield 14, 101, bytes(group)  # RT_GROUP_ICON


def has_embedded_certificate(executable: str) -> bool:
    """Detect protected PE resources. Release CI separately checks trust and identity."""
    import msvcrt

    enumerate_certs = ctypes.WinDLL("imagehlp", use_last_error=True).ImageEnumerateCertificates
    enumerate_certs.argtypes = [wintypes.HANDLE, wintypes.WORD, ctypes.POINTER(wintypes.DWORD),
                                ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    enumerate_certs.restype = wintypes.BOOL
    count = wintypes.DWORD()
    with open(executable, "rb") as image:
        handle = msvcrt.get_osfhandle(image.fileno())
        if not enumerate_certs(handle, 0xFF, ctypes.byref(count), None, 0):  # CERT_SECTION_TYPE_ANY
            raise ctypes.WinError(ctypes.get_last_error())
    return count.value > 0


def embed_player_icon(executable: str, path: str) -> None:
    # Never silently discard a requested icon or edit an authenticated PE.
    if has_embedded_certificate(executable):
        raise RuntimeError(
            "The Windows launcher template must be unsigned. Install a matching "
            "Windows platform plugin with the separate InfernuxPlayer.dll runtime."
        )
    resources = tuple(_icon_resources(path))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    begin = kernel.BeginUpdateResourceW
    begin.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    begin.restype = wintypes.HANDLE
    update = kernel.UpdateResourceW
    update.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wintypes.WORD,
                       ctypes.c_void_p, wintypes.DWORD]
    update.restype = wintypes.BOOL
    end = kernel.EndUpdateResourceW
    end.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    end.restype = wintypes.BOOL

    handle = begin(executable, False)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for kind, index, data in resources:
            if not update(handle, kind, index, 0x0409, data, len(data)):
                raise ctypes.WinError(ctypes.get_last_error())
    except BaseException:
        end(handle, True)
        raise
    if not end(handle, False):
        raise ctypes.WinError(ctypes.get_last_error())
