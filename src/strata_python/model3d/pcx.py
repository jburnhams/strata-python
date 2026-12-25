"""8-bit PCX, the picture Quake-era engines read, and the 256-colour palette they read it through.

The original Quake 2 ignores a skin's own palette and looks every index up in the game's (`pics/colormap.pcx`, inside
its `.pak` files), so a skin for it must be written with that palette. The palette is the game's and is not shipped
here: an app is told where the owner's copy is. Index 255 is see-through, so it is never used."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import struct

import numpy as np
from numpy.typing import NDArray
from PIL import Image

PALETTE_BYTES = 768
COLOURS = 255  # 0..254: 255 is transparent


def palette_from(data: bytes) -> bytes:
    """The palette in a PCX file, or in the `pics/colormap.pcx` of a `.pak`."""
    if data[:4] == b"PACK":
        data = _from_pak(data, "pics/colormap.pcx")
    if len(data) < 128 + PALETTE_BYTES + 1 or data[0] != 10 or data[-PALETTE_BYTES - 1] != 12:
        raise ValueError("The palette must come from an 8-bit PCX file or a .pak that holds pics/colormap.pcx.")
    return data[-PALETTE_BYTES:]


def _from_pak(data: bytes, wanted: str) -> bytes:
    if len(data) < 12:
        raise ValueError("The .pak file is cut short.")
    start, length = struct.unpack_from("<ii", data, 4)
    if start < 12 or length < 0 or start + length > len(data):
        raise ValueError("The .pak file is cut short.")
    for at in range(start, start + length - 63, 64):
        name, offset, size = struct.unpack_from("<56sii", data, at)
        if name.split(b"\0")[0].decode("ascii", "replace").lower() == wanted:
            return data[offset : offset + size]
    raise ValueError(f"The .pak file has no {wanted}.")


def own_palette(pixels: NDArray[np.uint8]) -> bytes:
    """A palette made from the picture itself, for engines that read a PCX's own."""
    chosen = Image.fromarray(pixels, "RGB").quantize(COLOURS, dither=Image.Dither.NONE).getpalette() or []
    return (bytes(chosen[: COLOURS * 3]) + bytes(PALETTE_BYTES))[:PALETTE_BYTES]


def indexed(pixels: NDArray[np.uint8], palette: bytes) -> NDArray[np.uint8]:
    """Each pixel of an (h, w, 3) picture as the index of the nearest palette colour, never 255."""
    colours = np.frombuffer(palette, np.uint8).reshape(256, 3)[:COLOURS].astype(np.int64)
    distinct, where = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = np.zeros(len(distinct), np.uint8)
    for start in range(0, len(distinct), 4096):  # in pieces: a whole sheet against the palette at once is large
        block = distinct[start : start + 4096].astype(np.int64)
        away = ((block[:, None, :] - colours[None, :, :]) ** 2 * np.array([2, 4, 3])).sum(axis=2)
        nearest[start : start + 4096] = away.argmin(axis=1)
    return nearest[where.reshape(pixels.shape[:2])]


def write(indices: NDArray[np.uint8], palette: bytes) -> bytes:
    """An (h, w) picture of palette indices as a run-length-encoded PCX."""
    height, width = indices.shape
    line = width + width % 2
    header = struct.pack("<BBBBHHHHHH", 10, 5, 1, 8, 0, 0, width - 1, height - 1, 72, 72)
    header += bytes(48) + struct.pack("<BBHH", 0, 1, line, 1)
    out = bytearray(header.ljust(128, b"\0"))
    for row in indices:
        values = row.tobytes().ljust(line, b"\0")
        at = 0
        while at < line:
            run = 1
            while run < 63 and at + run < line and values[at + run] == values[at]:
                run += 1
            if run > 1 or values[at] >= 0xC0:
                out.append(0xC0 | run)
            out.append(values[at])
            at += run
    out.append(12)
    out += palette
    return bytes(out)
