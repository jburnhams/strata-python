"""TEMPORARY diagnostic 2: which audio step differs between identical runs on Windows (always fails to show the report)."""

import hashlib
import os
import subprocess
from fractions import Fraction

from strata_python import effects, mediatime, render


def _pcm(cmd: list[str]) -> str:
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return f"{hashlib.md5(out).hexdigest()[:6]}/{len(out)}"  # noqa: S324


def test_diagnose(tmp_path):
    s = effects.make_schedule(effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5), Fraction(6), mediatime.Rate.parse(25))
    wav = str(tmp_path / "fx.wav")
    effects.audio_wav(s, wav, 48000)
    n = 6 * 48000
    base = f"sine=frequency=440:sample_rate=48000:duration=6,aformat=channel_layouts=stereo,apad,atrim=end_sample={n}[a];"
    stem = f"[1:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=end_sample={n}[b];"
    lim = "alimiter=limit=0.98:attack=5:release=50:level=0:latency=1"
    graphs = {
        "amix first": f"{base}{stem}[a][b]amix=inputs=2:duration=first:normalize=0,atrim=end_sample={n}",
        "amix longest": f"{base}{stem}[a][b]amix=inputs=2:duration=longest:normalize=0,atrim=end_sample={n}",
        "amix first + alimiter": f"{base}{stem}[a][b]amix=inputs=2:duration=first:normalize=0,{lim},atrim=end_sample={n}",
        "vibrato then amix": f"{base.replace('[a];', ',vibrato=f=7:d=0.4:enable=\\'between(t,1,3)\\'[a];')}{stem}[a][b]amix=inputs=2:duration=first:normalize=0,atrim=end_sample={n}",
        "amerge+pan": f"{base}{stem}[a][b]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3,atrim=end_sample={n}",
        "alimiter alone": f"{base}[a]{lim},atrim=end_sample={n}[o]".replace("[a]" + lim, "[a]" + lim),
        "vibrato alone": f"{base.replace('[a];', ',vibrato=f=7:d=0.4:enable=\\'between(t,1,3)\\'[o];')}".rstrip(";"),
    }
    lines = [f"ffmpeg {render.ffmpeg_version()} os={os.name} cpus={os.cpu_count()}"]
    for name, g in graphs.items():
        if "[o]" in g:
            cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-t", "6", "-i", "anullsrc=r=48000", "-i", wav, "-filter_complex", g, "-map", "[o]", "-f", "s16le", "-"]
        else:
            cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-t", "6", "-i", "anullsrc=r=48000", "-i", wav, "-filter_complex", g, "-f", "s16le", "-"]
        try:
            runs = [_pcm(cmd) for _ in range(6)]
        except subprocess.CalledProcessError as e:
            runs = [f"error {e.stderr!r}"]
        lines.append(f"{name:24s} {len(set(runs))} distinct {runs}")
    raise AssertionError("\n" + "\n".join(lines))
