"""Unit tests for `strata_python.render.frame_step` and `strata_python.render.render_still`."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from strata_python import media, mediatime, render
from strata_python.mediatime import Span

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
_FFMPEG_SKIP = pytest.mark.skipif(
    not HAVE_FFMPEG and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# 50 frames at 25 fps, flat grey of 16 + 2 * N so each frame's mean brightness identifies its frame index.
_NUMBERED = "geq=lum='16+2*N':cb=128:cr=128"


def _png_dimensions(png: bytes) -> tuple[int, int]:
    assert png.startswith(_PNG_SIGNATURE)
    assert png[12:16] == b"IHDR"
    width, height = struct.unpack(">II", png[16:24])
    return int(width), int(height)


def _png_yavg(png: bytes, tmp_path: Path, name: str) -> float:
    p = tmp_path / name
    p.write_bytes(png)
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(p),
            "-vf",
            "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    values = [float(line.split("=")[1]) for line in out.splitlines() if "YAVG" in line]
    assert len(values) == 1
    return values[0]


def _probe(
    fps: float | None,
    *,
    has_video: bool = True,
    raw: dict[str, object] | None = None,
) -> media.Probe:
    streams = (
        (
            media.Stream(
                index=0,
                kind="video",
                codec="h264",
                duration=2.0,
                bit_rate=None,
                width=320,
                height=240,
                fps=fps,
                raw=raw or {},
            ),
        )
        if has_video
        else ()
    )
    return media.Probe(
        path="a.mp4",
        format="mp4",
        duration=2.0,
        size=100,
        bit_rate=None,
        tags={},
        streams=streams,
        chapters=(),
        warnings=(),
        raw={},
    )


def test_frame_step() -> None:
    # Exact rational frame rate from ffprobe stream metadata (matches render._rate_of).
    assert render.frame_step(_probe(30000 / 1001, raw={"r_frame_rate": "30000/1001"})) == Fraction(1001, 30000)
    assert render.frame_step(_probe(None, raw={"avg_frame_rate": "24000/1001"})) == Fraction(1001, 24000)

    # Falls back to probe.video.fps when raw stream rates are absent or invalid.
    assert render.frame_step(_probe(25.0)) == Fraction(1, 25)
    assert render.frame_step(_probe(25.0, raw={"r_frame_rate": "not-a-rate"})) == Fraction(1, 25)
    assert render.frame_step(_probe(30000 / 1001)) == Fraction(1, 1) / mediatime.rational(f"{30000 / 1001:.6f}")

    # Missing video stream or non-positive / non-finite fps falls back to 1/30 s.
    assert render.frame_step(_probe(None, has_video=False)) == Fraction(1, 30)
    for bad_fps in (None, 0.0, -25.0, 1e-9, float("nan"), float("inf")):
        assert render.frame_step(_probe(bad_fps)) == Fraction(1, 30)


@_FFMPEG_SKIP
def test_render_still_full_res_offset_gap_and_empty_error(tmp_path: Path) -> None:
    if not HAVE_FFMPEG:
        pytest.fail("ffmpeg and ffprobe must be installed for this test")
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=320x240:rate=25:duration=2",
            "-vf",
            _NUMBERED,
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-g",
            "25",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ],
        check=True,
    )

    # Even when Output asks for height=120 / lossy crf=28, render_still renders at full source resolution (320x240).
    cuts: list[render.Cut | render.Gap] = [render.Cut(str(src), Span.of("10/25", "12/25"), interlace="progressive")]
    png0 = render.render_still(cuts, render.Output(height=120, crf=28, preset="slow"))
    assert _png_dimensions(png0) == (320, 240)
    # Frame 10 has Y = 16 + 2 * 10 = 36 (lossless round-trip).
    assert abs(_png_yavg(png0, tmp_path, "f10.png") - 36.0) <= 2.0

    # Seeking with offset_s > 0.0005 selects a later frame from the rendered edit.
    long_cuts: list[render.Cut | render.Gap] = [render.Cut(str(src), Span.of("0", "1"), interlace="progressive")]
    png_start = render.render_still(long_cuts, render.Output(), offset_s=0.0)
    png_later = render.render_still(long_cuts, render.Output(), offset_s=0.6)
    assert _png_dimensions(png_later) == (320, 240)
    assert _png_yavg(png_later, tmp_path, "later.png") > _png_yavg(png_start, tmp_path, "start.png") + 20.0

    # Supports Cut + Gap sequences: a frame inside the Cut is bright (frame 20 -> Y ~ 56), while seeking into the
    # trailing Gap yields a black frame (Y ~ 16 in studio-swing BT.709) distinct from the Cut.
    with_gap: list[render.Cut | render.Gap] = [
        render.Cut(str(src), Span.of("20/25", "24/25"), interlace="progressive"),
        render.Gap(Fraction(10, 25)),
    ]
    png_in_cut = render.render_still(with_gap, offset_s=0.0)
    png_in_gap = render.render_still(with_gap, offset_s=0.30)
    assert _png_dimensions(png_in_cut) == (320, 240)
    assert _png_dimensions(png_in_gap) == (320, 240)
    assert png_in_gap != png_in_cut
    cut_y = _png_yavg(png_in_cut, tmp_path, "in_cut.png")
    gap_y = _png_yavg(png_in_gap, tmp_path, "in_gap.png")
    assert abs(cut_y - 56.0) <= 2.0
    assert gap_y <= 18.0
    assert cut_y - gap_y > 30.0

    # Seeking past the end yields no frame and raises ValueError.
    with pytest.raises(ValueError, match="could not extract a video frame"):
        render.render_still(cuts, render.Output(), offset_s=10.0)
