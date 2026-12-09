"""TEMPORARY diagnostic 5: does `amix duration=first` (a tail dropped when the first input ends first) explain it?"""

import os
import subprocess
from typing import Any

from strata_python import effects, media, render
from strata_python.mediatime import Span

from test_effects import NO_WEAR


def test_diagnose(tmp_path):
    clip = str(tmp_path / "a.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=6",
                    "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", clip], check=True)  # fmt: skip
    real = media.ffmpeg
    mode: dict[str, Any] = {"swap": None}

    def wrapped(args, **kw):
        a = list(args)
        if mode["swap"] and "-filter_complex" in a:
            i = a.index("-filter_complex") + 1
            a[i] = a[i].replace("duration=first", mode["swap"])
        return real(a, **kw)

    media.ffmpeg = wrapped  # type: ignore[assignment]
    lines = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    fx = effects.Applied("vhs", {"rate": 1.0, **NO_WEAR}, seed=9, start=1, end=5)
    try:
        for name, swap in (("duration=first (as is)", None), ("duration=longest", "duration=longest"), ("duration=first again", None), ("duration=longest again", "duration=longest")):
            mode["swap"] = swap
            shas = []
            for i in range(14):
                r = render.render([render.Cut(clip, Span.of(0, 6), effects=(fx,))], str(tmp_path / f"o{i}.mp4"), output=render.Output(preset="ultrafast"))
                shas.append(r.sha256[:6])
            lines.append(f"{name:26s} {len(set(shas))} distinct of {len(shas)}: {sorted(set(shas))}")
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    raise AssertionError("\n" + "\n".join(lines))
