"""A focus pair fits itself to its shots (render measures them): the real ffmpeg on two pairs of clips, one alike and one
not. What the render says it measured is in the manifest; the blur at the cut is the same on both sides and it is
shallower and shorter for the pair that is alike."""

import subprocess

from strata_python import effects, render
from strata_python.mediatime import Span

W, H = 192, 144


def clip(path, source: str, vf: str = "null") -> str:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", source, "-vf", vf, "-t", "6", "-c:v", "libx264",
           "-preset", "ultrafast", "-crf", "0", "-pix_fmt", "yuv420p", str(path)]  # fmt: skip
    subprocess.run(cmd, check=True)
    return str(path)


def pair(tmp_path, name: str, a: str, b: str):
    cuts = [
        render.Cut(a, Span.of(0, 4), effects=(effects.Applied("focus", {"side": "out"}),)),
        render.Cut(b, Span.of(0, 5), effects=(effects.Applied("focus", {"side": "in"}),)),
    ]
    made = render.render(cuts, tmp_path / f"{name}.mp4", output=render.Output(preset="ultrafast"))
    out, inn = (effects.Schedule.from_json(c["effects"][0]) for c in made.cuts)
    return out, inn


def test_a_pair_of_alike_shots_gets_a_shallow_short_pull_and_unlike_shots_a_deep_one(tmp_path):
    a = clip(tmp_path / "a.mp4", f"testsrc2=size={W}x{H}:rate=25")
    near = clip(
        tmp_path / "near.mp4", f"testsrc2=size={W}x{H}:rate=25:decimals=1"
    )  # the same picture, one detail moved
    far = clip(tmp_path / "far.mp4", f"mandelbrot=size={W}x{H}:rate=25")
    n_out, n_in = pair(tmp_path, "near", a, near)
    f_out, f_in = pair(tmp_path, "far", a, far)
    assert n_out.params["difference"] == n_in.params["difference"] < 0.25
    assert f_out.params["difference"] == f_in.params["difference"] > 0.6
    assert n_out.curves["sigma"][-1] == n_in.curves["sigma"][0]
    assert f_out.curves["sigma"][-1] == f_in.curves["sigma"][0]
    assert n_out.curves["sigma"][-1] < 0.6 * f_out.curves["sigma"][-1]
    assert sum(x > 0 for x in n_out.curves["sigma"]) < 0.6 * sum(x > 0 for x in f_out.curves["sigma"])
