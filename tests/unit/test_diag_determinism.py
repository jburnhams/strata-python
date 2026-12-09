"""TEMPORARY diagnostic 4: is the generated wav the same every time, and the audio chain's inputs (always fails)."""

import glob
import hashlib
import os
import subprocess
from fractions import Fraction
from typing import Any

from strata_python import effects, media, mediatime, render
from strata_python.mediatime import Span

from test_effects import NO_WEAR


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()[:8]  # noqa: S324


def test_diagnose(tmp_path):
    report = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    rate = mediatime.Rate.parse(25)
    wavs = []
    for i in range(6):
        s = effects.make_schedule(effects.Applied("vhs", {"rate": 1.0, **NO_WEAR}, seed=9, start=1, end=5), Fraction(6), rate)
        p = str(tmp_path / f"w{i}.wav")
        effects.audio_wav(s, p, 48000, 0.0)
        wavs.append(_md5(open(p, "rb").read()))
    report.append(f"wav generated 6x: {len(set(wavs))} distinct {wavs}")
    clip = str(tmp_path / "a.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=6",
                    "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", clip], check=True)  # fmt: skip
    real = media.ffmpeg
    seen: list[dict[str, Any]] = []

    def wrapped(args, **kw):
        a = list(args)
        files = {}
        for f in glob.glob(os.path.join(os.path.dirname(a[a.index("-i", a.index("-i") + 1) + 1]) if False else "", "")):
            pass
        for x in a:
            if isinstance(x, str) and x.endswith(".wav") and os.path.exists(x):
                files[os.path.basename(x)] = _md5(open(x, "rb").read())
        seen.append({"wav": files, "graph_len": len(a[a.index("-filter_complex") + 1]) if "-filter_complex" in a else 0})
        return real(args, **kw)

    media.ffmpeg = wrapped  # type: ignore[assignment]
    try:
        fx = effects.Applied("vhs", {"rate": 1.0, **NO_WEAR}, seed=9, start=1, end=5)
        shas = []
        for i in range(4):
            r = render.render([render.Cut(clip, Span.of(0, 6), effects=(fx,))], str(tmp_path / f"o{i}.mp4"), output=render.Output(preset="ultrafast"))
            shas.append(r.sha256[:8])
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    report.append(f"render sha {len(set(shas))} distinct {shas}")
    report.append(f"wav inputs per render: {[s['wav'] for s in seen]}")
    raise AssertionError("\n" + "\n".join(report))
