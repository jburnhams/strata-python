"""The crossfade of a focus transition: the colours of one blurred shot turned into the next's as an eye sees them.

A straight mix of pixel values between two unlike colours sags in the middle: orange to blue passes through a dull grey,
and a mix of gamma-coded values darkens too. Here each pixel is mixed in OKLab's polar form (lightness, chroma, hue),
which is close to perceptually even: lightness and colourfulness move in a straight line, so nothing dips towards grey,
and hue turns the short way round.

- **A grey has no hue.** Hue moves by *chroma-weighted* progress, so a neutral pixel takes the other side's hue at once
  and its own (noise) hue never shows.
- **One direction for the whole picture.** Where two hues are nearly opposite, "the short way" flips from pixel to pixel
  and would draw an edge across a smooth wash. The direction is taken from the picture as a whole (`turn`), and a pixel
  within `_SEAM` of the opposite way round fades to the straight OKLab mix, which is continuous everywhere.

It runs on a few thousand pixels a frame (the pictures are blurred flat and mixed small, then enlarged), so plain
Python is enough and the result does not depend on a build's maths filters."""

from __future__ import annotations

import math
from collections.abc import Sequence

Lab = tuple[float, float, float]

_SEAM = math.pi / 6


def _linear(v: int) -> float:
    x = v / 255
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


_LINEAR = tuple(_linear(v) for v in range(256))


def oklab(r: int, g: int, b: int) -> Lab:
    """OKLab (Björn Ottosson, 2020) of an 8-bit sRGB or BT.709-primaries pixel."""
    lr, lg, lb = _LINEAR[r], _LINEAR[g], _LINEAR[b]
    long = (0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb) ** (1 / 3)
    medium = (0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb) ** (1 / 3)
    short = (0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb) ** (1 / 3)
    return (
        0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short,
        1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short,
        0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short,
    )


def _rgb_linear(lightness: float, a: float, b: float) -> tuple[float, float, float]:
    long = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    medium = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    short = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short,
        -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short,
        -0.0041960863 * long - 0.7034186147 * medium + 1.7076147010 * short,
    )


def _code(x: float) -> int:
    x = min(1.0, max(0.0, x))
    return round(255 * (x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055))


def srgb(lab: Lab) -> tuple[int, int, int]:
    """8-bit pixel of an OKLab colour; one outside the gamut loses chroma, not lightness or hue."""
    lightness, a, b = lab
    rgb = _rgb_linear(lightness, a, b)
    if min(rgb) < -0.0005 or max(rgb) > 1.0005:
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = (lo + hi) / 2
            trial = _rgb_linear(lightness, a * mid, b * mid)
            if min(trial) < -0.0005 or max(trial) > 1.0005:
                hi = mid
            else:
                lo = mid
        rgb = _rgb_linear(lightness, a * lo, b * lo)
    return _code(rgb[0]), _code(rgb[1]), _code(rgb[2])


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def turn(a: Sequence[Lab], b: Sequence[Lab]) -> float:
    """The picture's own hue turn from `a` to `b`: the mean of the pixels' turns, weighted by how colourful both are."""
    x = y = 0.0
    for p, q in zip(a, b, strict=True):
        weight = math.hypot(p[1], p[2]) * math.hypot(q[1], q[2])
        d = math.atan2(q[2], q[1]) - math.atan2(p[2], p[1])
        x += weight * math.cos(d)
        y += weight * math.sin(d)
    return math.atan2(y, x)


def mix(p: Lab, q: Lab, w: float, direction: float = 0.0) -> Lab:
    """`p` at `w` = 0, `q` at 1. `direction` is `turn` of the whole picture."""
    if w <= 0:
        return p
    if w >= 1:
        return q
    lightness = p[0] + (q[0] - p[0]) * w
    cp, cq = math.hypot(p[1], p[2]), math.hypot(q[1], q[2])
    chroma = cp + (cq - cp) * w
    if chroma <= 1e-9:
        return lightness, 0.0, 0.0
    hp, hq = math.atan2(p[2], p[1]), math.atan2(q[2], q[1])
    # the turn from p's hue to q's, taken within half a turn of the picture's own
    off = _wrap(hq - hp - direction)
    hue = hp + (direction + off) * (w * cq / chroma)
    a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    keep = min(1.0, (math.pi - abs(off)) / _SEAM)
    if keep < 1:
        a = keep * a + (1 - keep) * (p[1] + (q[1] - p[1]) * w)
        b = keep * b + (1 - keep) * (p[2] + (q[2] - p[2]) * w)
    return lightness, a, b


def pixels(raw: bytes) -> list[Lab]:
    """OKLab of packed rgb24."""
    return [oklab(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]


def weight(k: int, frames: int) -> float:
    """How far frame `k` of a crossfade `frames` long has gone: smooth at both ends, taken at the frame's middle."""
    x = (k + 0.5) / frames
    return x * x * (3 - 2 * x)


def crossfade(out: Sequence[bytes], into: Sequence[bytes]) -> bytes:
    """The two halves of a transition, `2h` rgb24 frames from the `h` frames ending the first shot (`out`) and the `h`
    starting the next (`into`). The first half is the first shot's own frames turning towards the next shot's first, the
    second half the next shot's own frames coming from the first's last, so both keep moving up to the cut."""
    h = len(out)
    if h != len(into) or not h:
        raise ValueError("a crossfade needs the same number of frames from each side")
    last, first = pixels(out[-1]), pixels(into[0])
    direction = turn(last, first)
    made = bytearray()
    for k in range(2 * h):
        a = pixels(out[k]) if k < h else last
        b = first if k < h else pixels(into[k - h])
        w = weight(k, 2 * h)
        for p, q in zip(a, b, strict=True):
            made += bytes(srgb(mix(p, q, w, direction)))
    return bytes(made)


def mean_image(frames: Sequence[bytes]) -> bytes:
    """The average of several rgb24 frames of one size: what a shot's last (or first) moments look like."""
    count = len(frames)
    return bytes(round(sum(f[i] for f in frames) / count) for i in range(len(frames[0])))


def difference(a: Sequence[bytes], b: Sequence[bytes], width: int, height: int) -> float:
    """How different two shots are, 0 (the same picture) to 1 (nothing in common), from rgb24 frames of the end of one
    and the start of the next, `width` x `height` (multiples of 12 each). Three things the colour blend has to hide: the
    shots' mean colours (OKLab distance), how their light is laid out (the lightness of 12 x 12 pixel cells) and how
    their colours are (the chroma of those cells); each scaled so that a very different pair is near 1, and averaged.
    The scales come from real tape: a cut inside one shot measures about 0.1, two moments of one scene about 0.4, two
    shots of the same room about 0.55, and shots of different places 0.65 to 0.95."""
    x, y = pixels(mean_image(a)), pixels(mean_image(b))
    mean = [[sum(p[k] for p in img) / len(img) for k in range(3)] for img in (x, y)]
    colour = math.dist(mean[0], mean[1])

    def cells(img: list[Lab]) -> list[Lab]:
        out: list[Lab] = []
        for j in range(0, height, 12):
            for i in range(0, width, 12):
                block = [img[(j + dj) * width + i + di] for dj in range(12) for di in range(12)]
                out.append((sum(p[0] for p in block), sum(p[1] for p in block), sum(p[2] for p in block)))
        return [(p[0] / 144, p[1] / 144, p[2] / 144) for p in out]

    ca, cb = cells(x), cells(y)
    light = sum(abs(p[0] - q[0]) for p, q in zip(ca, cb, strict=True)) / len(ca)
    tint = sum(math.dist(p[1:], q[1:]) for p, q in zip(ca, cb, strict=True)) / len(ca)
    return min(1.0, (min(1.0, light / 0.2) + min(1.0, colour / 0.08) + min(1.0, tint / 0.04)) / 3)
