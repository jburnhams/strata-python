"""TEMPORARY diagnostic 6: which element of the audio path of a real render is nondeterministic on Windows."""

import os
import subprocess
from typing import Any

from strata_python import effects, media, render
from strata_python.mediatime import Span


def _md5(path: str, kind: str) -> str:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{kind}", "-c", "copy", "-f", "md5", "-"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()[4:10]


VARIANTS: dict[str, str] = {
    "vibrato as is": "KEEP",
    "vibrato, no enable": "vibrato=f=7:d=0.400",
    "vibrato after aformat dbl": "aformat=sample_fmts=dbl,vibrato=f=7:d=0.400:enable='between(t,2.04,2.6)'",
    "vibrato d=0 (off)": "vibrato=f=7:d=0.0:enable='between(t,2.04,2.6)'",
    "chorus": "chorus=0.5:0.9:50:0.4:0.25:2:t:enable='between(t,2.04,2.6)'",
    "flanger": "flanger=delay=2:depth=2:speed=7:enable='between(t,2.04,2.6)'",
    "aphaser": "aphaser=speed=7:enable='between(t,2.04,2.6)'",
    "no vibrato": "anull",
}


def test_diagnose(tmp_path):
    clip = str(tmp_path / "a.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=6",
                    "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", clip], check=True)  # fmt: skip
    real = media.ffmpeg
    swaps: dict[str, Any] = {"now": "KEEP"}

    def wrapped(args, **kw):
        a = list(args)
        if swaps["now"] != "KEEP" and "-filter_complex" in a:
            i = a.index("-filter_complex") + 1
            g = a[i]
            s0 = g.index("vibrato")
            s1 = g.index("[a0prc0]", s0)
            a[i] = g[:s0] + swaps["now"] + g[s1:]
        return real(a, **kw)

    media.ffmpeg = wrapped  # type: ignore[assignment]
    lines = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    fx = effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5)
    try:
        for name, sw in VARIANTS.items():
            swaps["now"] = sw
            au = []
            errors = 0
            last = ""
            for i in range(14):
                p = str(tmp_path / "o.mp4")
                try:
                    render.render([render.Cut(clip, Span.of(0, 6), effects=(fx,))], p, output=render.Output(preset="ultrafast"))
                except media.MediaError as e:
                    errors += 1
                    last = str(e)[-120:].replace("\n", " ")
                    continue
                au.append(_md5(p, "a"))
            lines.append(f"{name:26s} audio {len(set(au))} distinct of {len(au)} ok; {errors} errors {last}")
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    raise AssertionError("\n" + "\n".join(lines))
