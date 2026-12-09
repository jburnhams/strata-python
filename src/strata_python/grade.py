"""Colour for a render: a per-cut fix and a per-output look, as ffmpeg filters, with the colourspace handled once.

    Cut("tape.mkv", span, grade=Grade(black=0.04, white=0.96, gain=(1.0, 0.97, 1.05), saturation=1.15))
    Output(look=Look("looks/warm-slide.cube", strength=0.7))

Why it is shaped this way (the research is in the ux/reels colour design, 2026-12-07):

- **Two layers.** A `Grade` is the *fix* for one cut (a shot's black and white points, white balance, saturation); the
  app estimates it, so it belongs to the source and is stored with it. A `Look` is a creative LUT for the *whole
  output*, chosen by the person, applied after the cuts are joined and never re-estimated. Changing the look changes
  only the render.
- **One colourspace.** Tape is BT.601 (PAL 625 or NTSC 525) and most LUTs expect Rec.709. Grading in whatever ffmpeg
  guesses makes every LUT slightly wrong, so `source_colour` picks the source's matrix (its own tags, else by size) and
  `to_709` converts once; the output is tagged BT.709. A grade and a look are applied in RGB with the matrix named
  on each side of the conversion (never the swscale default, which is 601), so a round trip through the grade does not
  shift colours.
- **A strength for a look.** `lut3d` has none, so a look below 1 is a blend of the graded and the ungraded picture.
  A `.cube` (or `.3dl`, `.dat`, `.m3d`) goes through `lut3d` with tetrahedral interpolation; a Hald CLUT picture (`.png`)
  through `haldclut` as one more input.
- **Plain data, in the manifest.** Both have `to_json`; a look records its file's SHA-256, so a render says which LUT made it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from strata_python import files, media

# What colourspace's `iall` calls each family of video standard ("bt601-6-625" is PAL, "bt601-6-525" NTSC).
_STANDARD = {
    "bt470bg": "bt601-6-625",
    "bt601-6-625": "bt601-6-625",
    "smpte170m": "bt601-6-525",
    "bt601-6-525": "bt601-6-525",
    "smpte240m": "smpte240m",
}
_HALD = {".png"}
_LUT3D = {".cube", ".3dl", ".dat", ".m3d"}


@dataclass(frozen=True)
class Grade:
    """A cut's fix, in Rec.709 RGB after conversion. `black` and `white` are the levels (0 to 1) that become black and
    white; `gain` is the red, green and blue multipliers (white balance); `saturation` is 1 for none. The default
    changes nothing and adds no filter."""

    black: float = 0.0
    white: float = 1.0
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    saturation: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.black < self.white <= 1.0:
            raise ValueError(f"levels must satisfy 0 <= black < white <= 1, not {self.black} and {self.white}")
        if len(self.gain) != 3 or any(not 0.25 <= g <= 4.0 for g in self.gain):
            raise ValueError(f"each gain must be between 0.25 and 4, not {self.gain}")
        if not 0.0 <= self.saturation <= 3.0:
            raise ValueError(f"saturation must be between 0 and 3, not {self.saturation}")

    @property
    def is_identity(self) -> bool:
        return self.black == 0.0 and self.white == 1.0 and self.gain == (1.0, 1.0, 1.0) and self.saturation == 1.0

    def to_json(self) -> dict[str, Any]:
        return {"black": self.black, "white": self.white, "gain": list(self.gain), "saturation": self.saturation}


@dataclass(frozen=True)
class Look:
    """A creative LUT for the whole output: a `.cube` (also `.3dl`, `.dat`, `.m3d`) or a Hald CLUT picture (`.png`),
    blended in at `strength` (0 is none, 1 is all of it). `.cube` is read through `lut3d` with `interp`."""

    path: str
    strength: float = 1.0
    interp: str = "tetrahedral"

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"a look's strength is 0 to 1, not {self.strength}")
        if self.interp not in ("nearest", "trilinear", "tetrahedral", "pyramid", "prism"):
            raise ValueError(f"unknown interpolation {self.interp!r}")
        if "'" in self.path:
            raise ValueError(
                f"{self.path}: a look's path cannot hold a single quote (a filtergraph cannot carry it safely)"
            )
        if self.kind == "lut3d" and os.path.splitext(self.path)[1].lower() == ".cube":
            read_cube_size(self.path)  # a clear error here rather than ffmpeg's

    @property
    def kind(self) -> str:
        ext = os.path.splitext(self.path)[1].lower()
        if ext in _HALD:
            return "haldclut"
        if ext in _LUT3D:
            return "lut3d"
        raise ValueError(
            f"{self.path}: a look is a {', '.join(sorted(_LUT3D))} file or a Hald CLUT {', '.join(sorted(_HALD))}"
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "strength": self.strength,
            "interp": self.interp,
            "sha256": files.sha256_hex(self.path),
        }


def source_colour(stream: media.Stream) -> str | None:
    """The matrix family of a video stream for `to_709`: "bt601-6-625", "bt601-6-525", "smpte240m", "bt2020", or None when it is
    already Rec.709 or a tag this module does not know. SDR BT.2020 is "bt2020"; HDR (PQ or HLG) is refused, since
    tagging it 709 would be wrong and a tone map is not this module's job (ValueError). Its own tag wins; untagged
    standard definition is 601 (625 lines from 501 up, else 525), untagged HD is 709."""
    tagged = str(stream.raw.get("color_space") or "").lower()
    trc = str(stream.raw.get("color_transfer") or "").lower()
    if trc in ("smpte2084", "arib-std-b67"):
        raise ValueError(f"an HDR source ({trc}) is not supported: tone-map it to SDR first")
    if tagged in _STANDARD:
        return _STANDARD[tagged]
    if tagged in ("bt2020nc", "bt2020c", "bt2020_ncl", "bt2020_cl"):
        return "bt2020"
    if tagged and tagged != "unknown":
        return None
    h = stream.height or 0
    if h >= 720:
        return None
    return "bt601-6-625" if h > 500 else "bt601-6-525"


def to_709(family: str | None) -> list[str]:
    """The filter that converts a stream of `family` (from `source_colour`) to Rec.709 primaries, curve and matrix; none
    for a stream that is already 709. `fast` skips the linear-light round trip: tape's curve is near 709's."""
    if family is None:
        return []
    return [f"colorspace=all=bt709:iall={family}:fast=1"]


def _rgb(body: list[str]) -> list[str]:
    """`body` (RGB filters) wrapped so the conversion in and out names Rec.709 and TV range on both sides."""
    return [
        "scale=in_color_matrix=bt709:in_range=tv", "format=gbrp", *body,
        "scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p",
    ]  # fmt: skip


def fix_filters(grade: Grade | None) -> list[str]:
    """The filters for a cut's `grade` (none for no grade or the identity), for a chain already in Rec.709."""
    if grade is None or grade.is_identity:
        return []
    out: list[str] = []
    rgb: list[str] = []
    if grade.black != 0.0 or grade.white != 1.0:
        lo, hi = f"{grade.black:.6f}", f"{grade.white:.6f}"
        rgb.append(f"colorlevels=rimin={lo}:gimin={lo}:bimin={lo}:rimax={hi}:gimax={hi}:bimax={hi}")
    if grade.gain != (1.0, 1.0, 1.0):
        r, g, b = (f"{x:.6f}" for x in grade.gain)
        rgb.append(f"colorchannelmixer=rr={r}:gg={g}:bb={b}")
    if rgb:
        out += _rgb(rgb)
    if grade.saturation != 1.0:
        out.append(f"eq=saturation={grade.saturation:.6f}")
    return out


def _escape(path: str) -> str:
    """A path as a filter option value: forward slashes, in single quotes (which a filtergraph reads literally), with the
    option parser's own colon escaped. Windows needs both: a drive letter's colon is an option separator."""
    p = os.path.abspath(path).replace("\\", "/")
    p = p.replace(":", "\\:")
    return f"'{p}'"


def blended_cube(look: Look, out: str | os.PathLike[str]) -> str:
    """Write `look`'s `.cube` mixed with the identity at its strength to `out` and return the path. A cut's chain is a plain
    list of filters (it is run again on its own to make the frames either side of a blend), so it cannot split and `blend`
    as `look_graph` does; a strength is the table itself moved toward "no change", which `lut3d` then reads, the same
    picture up to rounding."""
    size = read_cube_size(look.path)
    rows: list[tuple[float, float, float]] = []
    with open(look.path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            parts = raw.split("#", 1)[0].split()
            if len(parts) == 3 and parts[0].upper() not in ("DOMAIN_MIN", "DOMAIN_MAX", "LUT_3D_INPUT_RANGE"):
                try:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    continue  # TITLE "a b c" and the like
    last = size - 1
    k = look.strength

    if any(not 0.0 <= v <= 1.0 for row in rows for v in row):
        raise ValueError(f"{look.path}: a table with values outside 0 to 1 cannot be mixed to a partial strength")

    def mixed(r: float, g: float, b: float) -> Sequence[float]:
        i = round(r * last) + size * (round(g * last) + size * round(b * last))
        want = rows[i]
        return (r + (want[0] - r) * k, g + (want[1] - g) * k, b + (want[2] - b) * k)

    write_cube(out, mixed, size=size)
    return os.fspath(out)


def cut_look_filters(look: Look | None, work: str, tag: str) -> list[str]:
    """The filters that lay `look` on one cut's picture (already Rec.709), for a chain in a cut. Only a 3D `.cube` here: a Hald
    CLUT needs a second input and is for `Output.look`. A strength below 1 writes a mixed table into `work` as `tag`."""
    if look is None or look.strength == 0.0:
        return []
    if look.kind != "lut3d":
        raise ValueError(f"{look.path}: a cut's look is a 3D LUT file ({', '.join(sorted(_LUT3D))}), not a Hald CLUT")
    path = look.path
    if look.strength < 1.0:
        if (
            look.interp == "nearest"
        ):  # the mixed table's nodes sit off the original colours, so a nearest pick would posterize
            raise ValueError(f"{path}: a cut's look below full strength cannot use nearest interpolation")
        if os.path.splitext(path)[1].lower() != ".cube":
            raise ValueError(
                f"{path}: a cut's look below full strength needs a .cube file (the table is mixed with no change)"
            )
        path = blended_cube(look, os.path.join(work, f"look-{tag}.cube"))
    return _rgb([f"lut3d=file={_escape(path)}:interp={look.interp}"])


def look_graph(look: Look, source: str, extra_input: int | None, target: str) -> list[str]:
    """The graph lines that apply `look` to the stream labelled `source`, giving `target`. A Hald CLUT is input
    number `extra_input`. At strength 0 it only passes the picture on."""
    if look.strength == 0.0:
        return [f"[{source}]null[{target}]"]
    blended = look.strength < 1.0
    lines: list[str] = []
    into = source
    if blended:
        lines.append(f"[{source}]split[{source}_a][{source}_b]")
        into = f"{source}_a"
    graded = f"{target}_full" if blended else target
    if look.kind == "haldclut":
        if extra_input is None:
            raise ValueError("a Hald CLUT look needs its picture as an input")
        # The clut is a second input; the conversion into RGB comes before it and out of RGB after.
        lines += [
            # Packed rgb24, not gbrp: ffmpeg 6.1's haldclut swaps red and blue on planar GBR (checked 2026-12-07).
            f"[{into}]scale=in_color_matrix=bt709:in_range=tv,format=rgb24[{target}_in]",
            f"[{target}_in][{extra_input}:v]haldclut=interp={look.interp}[{target}_rgb]",
            f"[{target}_rgb]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[{graded}]",
        ]
    else:
        body = ",".join(_rgb([f"lut3d=file={_escape(look.path)}:interp={look.interp}"]))
        lines.append(f"[{into}]{body}[{graded}]")
    if blended:
        # Strength: the ungraded picture below, the graded one on top at `strength`.
        lines.append(
            # `blend`'s first input is the top layer and `all_opacity` is its weight, so the graded picture goes first.
            f"[{graded}][{source}_b]blend=all_mode=normal:all_opacity={look.strength:.6f},format=yuv420p[{target}]"
        )
    return lines


# --- .cube files -----------------------------------------------------------------------------------------------------


def read_cube_size(path: str | os.PathLike[str]) -> int:
    """The size N of a 3D `.cube` file (`LUT_3D_SIZE N`), after checking that it has the N^3 rows it promises and
    the default 0 to 1 domain. ValueError says what is wrong; a 1D table is refused (ffmpeg's `lut1d` is another step)."""
    size = 0
    rows = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            word = line.split(None, 1)[0].upper()
            if word == "LUT_3D_SIZE":
                size = int(line.split()[1])
            elif word == "LUT_1D_SIZE":
                raise ValueError(f"{path}: a 1D LUT is not supported as a look")
            elif word in ("DOMAIN_MIN", "DOMAIN_MAX"):
                values = [float(x) for x in line.split()[1:]]
                want = 0.0 if word == "DOMAIN_MIN" else 1.0
                if any(v != want for v in values):
                    raise ValueError(f"{path}: a domain other than 0 to 1 is not supported")
            elif word == "LUT_3D_INPUT_RANGE":
                if [float(x) for x in line.split()[1:]] != [0.0, 1.0]:
                    raise ValueError(f"{path}: an input range other than 0 to 1 is not supported")
            elif word in ("TITLE", "LUT_IN_VIDEO_RANGE", "LUT_OUT_VIDEO_RANGE"):
                continue
            else:
                parts = line.split()
                if len(parts) == 3:
                    _ = [float(x) for x in parts]  # three numbers, or a ValueError naming the bad one
                    rows += 1
    if size < 2:
        raise ValueError(f"{path}: no LUT_3D_SIZE")
    if rows != size**3:
        raise ValueError(f"{path}: {rows} rows, but a size {size} table has {size**3}")
    return size


def write_cube(
    path: str | os.PathLike[str],
    fn: Callable[[float, float, float], Sequence[float]],
    *,
    size: int = 33,
    title: str = "",
) -> None:
    """Write a 3D `.cube` of `size` points a side whose entry for input (r, g, b), each 0 to 1, is `fn(r, g, b)`. Red
    changes fastest, as the format has it. Values are clamped to 0..1 so a look cannot write what a reader refuses."""
    if size < 2:
        raise ValueError("a LUT needs at least 2 points a side")
    last = size - 1
    lines = [f'TITLE "{title}"' if title else "# generated", f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                out = fn(r / last, g / last, b / last)
                lines.append(" ".join(f"{min(1.0, max(0.0, float(v))):.6f}" for v in out))
    with files.atomic_path(path) as tmp, open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
