"""TEMPORARY diagnostic: which stream of a render differs between identical runs, and under which settings (always fails
so the report shows in the CI log)."""

import os
import subprocess
from typing import Any

from strata_python import effects, media, render
from strata_python.mediatime import Span

from test_effects import NO_WEAR, only  # noqa: F401


def _md5(path: str, kind: str) -> str:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{kind}", "-c", "copy", "-f", "md5", "-"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def test_diagnose(tmp_path):
    clip = str(tmp_path / "a.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=6",
                    "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", clip], check=True)  # fmt: skip
    real = media.ffmpeg
    patch: dict[str, Any] = {"front": [], "threads": None}

    def wrapped(args, **kw):
        args = list(args)
        if patch["threads"] is not None and "-threads" in args:
            args[args.index("-threads") + 1] = str(patch["threads"])
        return real([*patch["front"], *args], **kw)

    media.ffmpeg = wrapped  # type: ignore[assignment]
    vhs = effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5)
    focus = effects.Applied("focus", {"side": "out"}, start=4, end=6)
    lines = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    configs: dict[str, tuple[tuple[Any, ...], tuple[Any, ...], list[str], int | None]] = {
        "vhs+focus": ((vhs,), (focus,), [], None),
        "vhs only": ((vhs,), (), [], None),
        "focus only": ((), (focus,), [], None),
        "vhs+focus, filter threads 1": ((vhs,), (focus,), ["-filter_threads", "1", "-filter_complex_threads", "1"], None),
        "vhs+focus, x264 threads 1": ((vhs,), (focus,), [], 1),
        "vhs events, no wear": ((effects.Applied("vhs", {"rate": 1.0, **NO_WEAR}, seed=9, start=1, end=5),), (), [], None),
        "vhs wear only": ((effects.Applied("vhs", {"rate": 0}, seed=9, start=1, end=5),), (), [], None),
        "vhs noise only": ((effects.Applied("vhs", {"rate": 0, **NO_WEAR, "noise": 6}, seed=9, start=1, end=5),), (), [], None),
        "vhs picture only": ((effects.Applied("vhs", {"rate": 0, **NO_WEAR, "scanlines": 0.3, "interlace": 0.5, "detail": 0.6}, seed=9, start=1, end=5),), (), [], None),
    }
    try:
        for name, (cut_fx, out_fx, front, threads) in configs.items():
            patch["front"], patch["threads"] = front, threads
            vid: list[str] = []
            aud: list[str] = []
            for i in range(3):
                path = str(tmp_path / f"{name.replace(' ', '_').replace(',', '').replace('+', '_')}{i}.mp4")
                render.render([render.Cut(clip, Span.of(0, 6), effects=cut_fx)], path, output=render.Output(preset="ultrafast", effects=out_fx))
                vid.append(_md5(path, "v")[:8])
                aud.append(_md5(path, "a")[:8])
            lines.append(f"{name:34s} video {len(set(vid))} distinct {vid}  audio {len(set(aud))} distinct {aud}")
    finally:
        media.ffmpeg = real  # type: ignore[assignment]
    raise AssertionError("\n" + "\n".join(lines))
