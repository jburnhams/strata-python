"""Deterministic SVG -> PNG rendering via `resvg-py` (with optional `rsvg-convert` interoperability check)."""

import io
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any

import resvg_py
from PIL import Image


def render_svg_to_png(
    svg: str,
    *,
    width: int | None = None,
    height: int | None = None,
    background: str = "#ffffff",
    font_files: Sequence[str] = (),
) -> bytes:
    """Render `svg` deterministically to an RGB PNG using `resvg-py` over an opaque `background`.

    System fonts are never loaded (a render must not depend on the machine), so a `<text>` is drawn only in a font named
    in `font_files` (paths to `.ttf` or `.otf` files) and chosen by the SVG's `font-family`; with none given, text draws
    nothing. A caller that draws labels passes the font the picture's `Drawing.font_family` names."""
    kwargs: dict[str, Any] = {"svg_string": svg, "background": background, "skip_system_fonts": True}
    if font_files:
        kwargs["font_files"] = [str(f) for f in font_files]
    if width is not None:
        kwargs["width"] = int(width)
    if height is not None:
        kwargs["height"] = int(height)
    raw = resvg_py.svg_to_bytes(**kwargs)
    # Normalise through Pillow into RGB (flattening any residual alpha on white) so metrics see uniform 3-channel PNGs.
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        if width is not None and height is not None and rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="PNG", optimize=True)
        return out.getvalue()


def rsvg_convert_available() -> bool:
    """Whether `rsvg-convert` is on PATH for secondary interoperability verification."""
    return shutil.which("rsvg-convert") is not None


def render_svg_with_rsvg(
    svg: str, *, width: int | None = None, height: int | None = None
) -> bytes:  # pragma: no cover - POSIX tool; the Linux leg runs it
    """Secondary SVG renderer via `rsvg-convert` for cross-renderer validation."""
    exe = shutil.which("rsvg-convert")
    if exe is None:
        raise RuntimeError("rsvg-convert is not installed on PATH.")
    cmd = [exe, "--format=png", "--background-color=white"]
    if width is not None:
        cmd.extend(["--width", str(int(width))])
    if height is not None:
        cmd.extend(["--height", str(int(height))])
    proc = subprocess.run(cmd, input=svg.encode("utf-8"), capture_output=True, check=True, timeout=30)  # noqa: S603
    return proc.stdout
