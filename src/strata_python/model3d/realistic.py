"""The realistic look: handed to Blender in a process of its own, because `bpy` is large, needs exactly Python 3.13 and
keeps global state, so nothing here depends on it: the app passes the path of a Python that has it."""

import io
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

from strata_python.model3d import still

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_render.py")
SIZE = 1024
VEIL = 28  # of 255: more than the veil, less than the shadow under a thing


def draw(glb: str, python: str, size: int = SIZE) -> bytes:
    """A PNG of the model in the file `glb`. ValueError, saying why, when it cannot be drawn here."""
    if not python:
        raise ValueError("Realistic pictures need Blender: a Python that has bpy.")
    forward = still.camera()[2]
    view = [str(float(n)) for n in (*forward, still.MARGIN, still.FOV)]
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, "picture.png")
        try:
            ran = subprocess.run(  # noqa: S603 - our own script, run by the Python the owner named
                [python, SCRIPT, glb, out, str(size), *view], capture_output=True, text=True, timeout=600, check=False
            )
        except subprocess.TimeoutExpired as late:
            raise ValueError("Blender did not draw the picture within ten minutes.") from late
        if ran.returncode or not os.path.isfile(out):
            last = (ran.stderr.strip() or ran.stdout.strip() or "no message").splitlines()[-1]
            raise ValueError(f"Blender did not draw the picture: {last}")
        with open(out, "rb") as f:
            return _clear(f.read())


def _clear(png: bytes) -> bytes:
    """Blender's shadow floor leaves a faint veil of black over the whole picture: take that much off the black pixels,
    so the ground is properly transparent."""
    with Image.open(io.BytesIO(png)) as im:
        pixels = np.array(im.convert("RGBA"), dtype=np.int32)
    black = pixels[..., :3].max(axis=2) < 8
    pixels[..., 3][black] = np.clip(pixels[..., 3][black] - VEIL, 0, None) * 255 // (255 - VEIL)
    out = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8), "RGBA").save(out, "PNG")
    return out.getvalue()
