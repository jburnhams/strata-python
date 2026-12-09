"""TEMPORARY diagnostic 3: the render's own audio graph, as PCM and as AAC, repeated (always fails to show the report)."""

import hashlib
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
    report: list[str] = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    state: dict[str, Any] = {"on": False}

    def wrapped(args, **kw):
        out = real(args, **kw)
        if state["on"] and "-filter_complex" in args:
            state["on"] = False
            a = list(args)
            graph = a[a.index("-filter_complex") + 1]
            inputs = a[: a.index("-filter_complex")]
            base = ["ffmpeg", "-v", "error", "-nostdin", *inputs, "-filter_complex", graph]
            pcm, aac = [], []
            for _ in range(6):
                p = subprocess.run([*base, "-map", "[a]", "-f", "s16le", "-", "-map", "[v]", "-f", "null", "-"], capture_output=True)
                pcm.append(f"{hashlib.md5(p.stdout).hexdigest()[:6]}/{len(p.stdout)}" if p.returncode == 0 else f"err {p.stderr[-200:]!r}")  # noqa: S324
                q = subprocess.run([*base, "-map", "[a]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-f", "adts", "-", "-map", "[v]", "-f", "null", "-"], capture_output=True)
                aac.append(f"{hashlib.md5(q.stdout).hexdigest()[:6]}/{len(q.stdout)}" if q.returncode == 0 else "err")  # noqa: S324
            report.append(f"graph audio: pcm {len(set(pcm))} distinct {pcm}")
            report.append(f"graph audio: aac {len(set(aac))} distinct {aac}")
            report.append("graph: " + graph[:900])
        return out

    media.ffmpeg = wrapped  # type: ignore[assignment]
    try:
        fx = effects.Applied("vhs", {"rate": 1.0, **NO_WEAR}, seed=9, start=1, end=5)
        state["on"] = True
        render.render([render.Cut(clip, Span.of(0, 6), effects=(fx,))], str(tmp_path / "o.mp4"), output=render.Output(preset="ultrafast"))
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    raise AssertionError("\n" + "\n".join(report))
