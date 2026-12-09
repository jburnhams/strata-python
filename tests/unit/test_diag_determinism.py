"""TEMPORARY diagnostic 6: which element of the audio path of a real render is nondeterministic on Windows."""

import os
import subprocess
from typing import Any

from strata_python import effects, media, render
from strata_python.mediatime import Span


def _md5(path: str, kind: str) -> str:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{kind}", "-c", "copy", "-f", "md5", "-"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()[4:10]


VARIANTS: dict[str, list[tuple[str, str]]] = {
    "as is": [],
    "as is again": [],
    "no vibrato again": [("vibrato", "anull,#")],
    "no alimiter": [("alimiter=limit=0.98:attack=5:release=50:level=0:latency=1,", "")],
    "amerge+pan for amix": [("amix=inputs=2:duration=first:normalize=0", "amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3")],
    "no stem (no amix)": [("[a0prc0][a0fxc00]amix=inputs=2:duration=first:normalize=0,", "[a0fxc00]anullsink;[a0prc0]")],
    "no concat": [("[v0][a0]concat=n=1:v=1:a=1[v][a]", "[v0]null[v];[a0]anull[a]")],
    "no vibrato": [("vibrato", "anull,#")],
}


def test_diagnose(tmp_path):
    clip = str(tmp_path / "a.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=6",
                    "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", clip], check=True)  # fmt: skip
    real = media.ffmpeg
    swaps: dict[str, Any] = {"now": []}

    def wrapped(args, **kw):
        a = list(args)
        if swaps["now"] and "-filter_complex" in a:
            i = a.index("-filter_complex") + 1
            for old, new in swaps["now"]:
                if old == "vibrato":  # drop the whole vibrato filter
                    g = a[i]
                    s0 = g.index("vibrato")
                    s1 = g.index("[a0prc0]", s0)
                    g = g[:s0] + "anull" + g[s1:]
                    a[i] = g
                else:
                    a[i] = a[i].replace(old, new)
        return real(a, **kw)

    media.ffmpeg = wrapped  # type: ignore[assignment]
    lines = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    fx = effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5)
    try:
        for name, sw in VARIANTS.items():
            swaps["now"] = sw
            v, au = [], []
            errors = 0
            for i in range(12):
                p = str(tmp_path / "o.mp4")
                try:
                    render.render([render.Cut(clip, Span.of(0, 6), effects=(fx,))], p, output=render.Output(preset="ultrafast"))
                except media.MediaError as e:
                    errors += 1
                    last = str(e)[-160:].replace("\n", " ")
                    continue
                v.append(_md5(p, "v"))
                au.append(_md5(p, "a"))
            lines.append(f"{name:22s} video {len(set(v))} distinct, audio {len(set(au))} distinct of {len(v)} ok; {errors} errors" + (f" ({last})" if errors else ""))
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    raise AssertionError("\n" + "\n".join(lines))
