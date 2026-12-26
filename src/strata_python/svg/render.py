"""Deterministic SVG -> PNG rendering via `resvg-py` (with optional `rsvg-convert` interoperability check)."""

import io
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any

import resvg_py
from PIL import Image

from strata_python.svg.bg import strip_svg_background

__all__ = ["render_svg_to_png", "render_svg_with_rsvg", "rsvg_convert_available", "strip_svg_background"]


def render_svg_to_png(
    svg: str,
    *,
    width: int | None = None,
    height: int | None = None,
    background: str | None = "#ffffff",
    strip_background: bool = False,
    font_files: Sequence[str] = (),
) -> bytes:
    """Render `svg` deterministically to a PNG using `resvg-py`.

    Pass `background=None` or `background="transparent"` to preserve alpha (RGBA PNG). Pass `strip_background=True`
    to remove a leading full-canvas background `<rect>` before rasterizing. System fonts are never loaded (a render
    must not depend on the machine), so a `<text>` is drawn only in a font named in `font_files` (paths to `.ttf` or
    `.otf` files) and chosen by the SVG's `font-family`; with none given, text draws nothing."""
    source = strip_svg_background(svg) if strip_background else svg
    transparent = background is None or background.strip().lower() == "transparent"
    kwargs: dict[str, Any] = {"svg_string": source, "skip_system_fonts": True}
    if not transparent:
        kwargs["background"] = background
    if font_files:
        kwargs["font_files"] = [str(f) for f in font_files]
    if width is not None:
        kwargs["width"] = int(width)
    if height is not None:
        kwargs["height"] = int(height)
    raw = resvg_py.svg_to_bytes(**kwargs)
    mode = "RGBA" if transparent else "RGB"
    with Image.open(io.BytesIO(raw)) as im:
        converted = im.convert(mode)
        if width is not None and height is not None and converted.size != (width, height):
            converted = converted.resize((width, height), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        converted.save(out, format="PNG", optimize=True)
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
