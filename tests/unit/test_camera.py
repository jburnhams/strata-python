"""effects.camera: the window's path, the handheld wobble, what the source was used for, and a real render.

The render test is the point of the design (crop from the source, resize once): a 2x zoom into a 4K frame shown at 720p must
match the true frame (the 4K crop shrunk once) far better than a zoom made after the fit would."""

import itertools
import math
import os
import shutil
import subprocess
from fractions import Fraction

import pytest

from strata_python import effects, mediatime, render
from strata_python.effects import camera
from strata_python.effects.camera import CameraParams, Waypoint
from strata_python.mediatime import Span

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")) and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)
R25 = mediatime.Rate.parse(25)


def sched(params: dict, seconds: int = 4, seed: int = 1):
    return effects.make_schedule(effects.Applied("camera", params, seed), Fraction(seconds), R25)


PUSH = {"waypoints": [{"t": 0, "zoom": 1.0}, {"t": 1, "cx": 0.7, "cy": 0.4, "zoom": 2.0}]}


def test_settings_are_checked_and_a_path_round_trips_as_json():
    p = CameraParams.from_json(PUSH)
    assert p.waypoints[1] == Waypoint(1, 0.7, 0.4, 2.0, "inout")
    assert CameraParams.from_json(p.to_json()) == p
    a = effects.Applied("camera", PUSH)
    assert effects.Applied.from_json(a.to_json()) == a
    for bad, match in (
        ({"waypoints": [{"t": 0.5}, {"t": 0.5}]}, "must be after the waypoint before"),
        ({"waypoints": [{"t": 2}]}, "t must be between 0 and 1"),
        ({"waypoints": [{"t": 0, "zoom": 0.5}]}, "zoom must be between 1 and 8"),
        ({"waypoints": [{"t": 0, "cx": 1.5}]}, "must be on the frame"),
        ({"waypoints": [{"t": 0, "ease": "bounce"}]}, "ease must be one of"),
        ({"waypoints": [{"cx": 0.5}]}, "needs t"),
        ({"waypoints": [3]}, "must be an object"),
        ({"waypoints": [{"t": "a"}]}, "t must be a finite number"),
        ({"shake": 2}, "must be between 0 and 1"),
        ({"interpolation": "jerky"}, "must be one of"),
    ):
        with pytest.raises(ValueError, match=match):
            CameraParams.from_json(bad)
    fields = {f["name"]: f for f in effects.schema("camera")}
    assert fields["waypoints"]["kind"] == "waypoints" and fields["shake"]["max"] == 1  # noqa: PT018
    assert effects.stage("camera") == "pre" and effects.stage("vhs") == "post"  # noqa: PT018


def test_an_eased_path_starts_and_ends_on_its_points_and_never_overshoots():
    s = sched(PUSH)
    cx, zoom = s.curves["cx"], s.curves["zoom"]
    assert (cx[0], zoom[0]) == (0.5, 1.0)
    assert abs(zoom[-1] - 2.0) < 0.03 and abs(cx[-1] - 0.7) < 0.01  # the last frame is one short of the end  # noqa: PT018
    assert all(b >= a for a, b in itertools.pairwise(zoom)) and max(zoom) <= 2.0  # noqa: PT018
    mid = zoom[len(zoom) // 2]
    assert abs(mid - math.sqrt(2)) < 0.02  # the zoom is eased in its logarithm: half way is the geometric mean
    ev = {e.kind for e in s.events}
    assert ev == {"waypoint", "move"}


def test_ease_kinds_and_hold_behave():
    flat = sched({"waypoints": [{"t": 0}, {"t": 1, "cx": 0.9, "ease": "hold"}]}, 2).curves["cx"]
    assert set(flat) == {0.5}  # holds until the end, where it would jump
    lin = sched({"waypoints": [{"t": 0}, {"t": 1, "cx": 0.9, "ease": "linear"}]}, 2).curves["cx"]
    assert abs(lin[25] - 0.7) < 0.01
    slow = sched({"waypoints": [{"t": 0}, {"t": 1, "cx": 0.9, "ease": "in"}]}, 2).curves["cx"]
    fast = sched({"waypoints": [{"t": 0}, {"t": 1, "cx": 0.9, "ease": "out"}]}, 2).curves["cx"]
    assert slow[25] < lin[25] < fast[25]


def test_a_smooth_path_runs_through_the_middle_points_without_stopping():
    pts = [{"t": 0, "cx": 0.2}, {"t": 0.5, "cx": 0.5}, {"t": 1, "cx": 0.8}]
    smooth = sched({"waypoints": pts, "interpolation": "smooth"}, 4).curves["cx"]
    eased = sched({"waypoints": pts, "interpolation": "eased"}, 4).curves["cx"]
    speed = lambda c, k: abs(c[k + 1] - c[k - 1])  # noqa: E731
    assert speed(eased, 50) < 0.002 < speed(smooth, 50)  # eased stops at the middle point, smooth passes through it
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(smooth))  # monotone: no overshoot


def test_no_waypoints_and_no_shake_is_a_still_window_and_one_waypoint_holds():
    s = sched({})
    assert set(s.curves["zoom"]) == {1.0} and set(s.curves["cx"]) == {0.5}  # noqa: PT018
    one = sched({"waypoints": [{"t": 0.3, "cx": 0.2, "zoom": 3}]})
    assert set(one.curves["zoom"]) == {3.0}


def test_handheld_is_seeded_small_breathes_and_leaves_room():
    s = sched({"shake": 1.0}, 6, seed=7)
    assert s == sched({"shake": 1.0}, 6, seed=7) and s != sched({"shake": 1.0}, 6, seed=8)  # noqa: PT018
    cx, zoom = s.curves["cx"], s.curves["zoom"]
    assert 0.003 < max(cx) - min(cx) < 0.06  # a wobble, not a pan
    assert min(zoom) > 1.0 and max(zoom) - min(zoom) > 0.002  # a little in, and the zoom breathes  # noqa: PT018
    assert {e.kind for e in s.events} == {"shake"}
    calm = sched({"shake": 0.2}, 6, seed=7).curves["cx"]
    assert max(calm) - min(calm) < max(cx) - min(cx)  # one knob
    steps = [abs(b - a) for a, b in itertools.pairwise(cx)]
    assert max(steps) < 0.005  # no frame-to-frame jumps: it is a sway, not noise


def test_the_window_stays_inside_the_frame_and_the_output_shape():
    s = sched(
        {
            "waypoints": [{"t": 0, "cx": 0.0, "cy": 0.0, "zoom": 4}, {"t": 1, "cx": 1.0, "cy": 1.0, "zoom": 4}],
            "shake": 1,
        }
    )
    for src_w, src_h in ((3840, 2160), (720, 576), (1080, 1920), (100, 1920)):
        for x, y, w, h in camera.windows(s, src_w, src_h, 1280, 720):
            assert x >= 0 and y >= 0 and x + w <= src_w + 1e-6 and y + h <= src_h + 1e-6  # noqa: PT018
            assert abs(w / h - 1280 / 720) < 1e-6


def test_the_summary_is_a_ratio_of_the_source_the_smallest_window_and_the_upscale_it_needs():
    s = sched(PUSH)
    big = camera.summary(s, 3840, 2160, 1280, 720)
    assert abs(big["used_min"] - 0.5) < 0.01 and mediatime.rational(big["used_at"]) >= 3  # noqa: PT018
    assert big["needed_scale"] < 1 and big["needed_source_height"] == 1440  # a 4K source is more than enough  # noqa: PT018
    wide = camera.summary(sched({"waypoints": [{"t": 0, "zoom": 1}]}), 3840, 1080, 1280, 720)
    assert (
        wide["needed_source_height"] == 720
    )  # from the window's own shape (1920 x 1080 into 720), not the width share
    small = camera.summary(s, 720, 576, 1280, 720)
    assert small["needed_scale"] > 3  # the same move over a tape is enlarged more than three times
    # The ratio is the window's, not the file's: a 4:3 tape into 16:9 is limited by its height (a 16:9 window of its
    # 720 width is 405 tall at zoom 1 and half that at 2), not its width.
    assert abs(small["used_min"] - (720 / 2 * 9 / 16) / 576) < 1e-3
    assert abs(small["needed_scale"] - 1280 / 360) < 0.01
    assert big["path"][0]["t"] == 0
    only = sched({"waypoints": [{"t": 0, "zoom": 4}]})
    assert camera.summary(only, 1920, 1080, 1920, 1080)["needed_source_height"] == 4320


def test_a_camera_does_not_belong_on_an_output_and_has_no_sound():
    s = sched(PUSH)
    assert not effects.has_sound(s)
    with pytest.raises(ValueError, match="belongs on a Cut"):
        effects.video_filters(s, 1280, 720, "/tmp")


def test_knots_write_a_path_as_a_short_expression_within_tolerance():
    values = [math.sin(k / 12) * 100 for k in range(300)]
    knots = camera._knots(values, 0.5)
    assert 5 < len(knots) < 150
    expr = camera._tree(knots)
    assert len(expr) < 24000 and expr.count("if(") == len(knots) - 2  # noqa: PT018
    for k in (0, 57, 150, 299):  # check by reading the line back
        (a, va), (b, vb) = next((p, q) for p, q in itertools.pairwise(knots) if p[0] <= k <= q[0])
        assert abs(va + (vb - va) * (k - a) / max(b - a, 1) - values[k]) <= 0.5 + 1e-9


def test_prescale_only_enlarges_when_the_window_is_thin_on_pixels():
    s = sched({"waypoints": [{"t": 0, "zoom": 1}, {"t": 1, "zoom": 2}]})
    assert camera.prescale(camera.windows(s, 3840, 2160, 1280, 720), 3840, 2160, 1280) == 1.0
    f = camera.prescale(camera.windows(s, 720, 576, 1280, 720), 720, 576, 1280)
    assert 3 < f < 8192 / 720


def test_the_filters_name_the_prescale_the_path_and_the_output_size():
    s = sched(PUSH)
    big = camera.video_filters(s, 3840, 2160, 1280, 720)
    assert len(big) == 1 and big[0].startswith("zoompan=") and "s=1280x720" in big[0] and "fps=25/1" in big[0]  # noqa: PT018
    small = camera.video_filters(s, 720, 576, 1280, 720)
    assert small[0].startswith("scale=")
    assert "lanczos" in small[0]
    late = effects.make_schedule(effects.Applied("camera", PUSH, start=Fraction(1), end=Fraction(3)), Fraction(4), R25)
    assert "lt(on,25)" in camera.video_filters(late, 3840, 2160, 1280, 720)[0]  # holds the first window before the item


# --- against the real ffmpeg ---------------------------------------------------------------------------------------------


def _psnr(a: str, b: str) -> float:
    """PSNR of the brightness alone, so a colour matrix or chroma subsampling cannot hide or fake a lost detail."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            a,
            "-i",
            b,
            "-lavfi",
            "[0]format=gray[a];[1]format=gray[b];[a][b]psnr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    return float(out.rsplit("average:", 1)[1].split()[0])


@needs_ffmpeg
def test_a_zoom_into_a_4k_frame_at_720p_is_sharp_because_it_crops_before_it_resizes(tmp_path):
    src = str(tmp_path / "hi.mp4")
    png = str(tmp_path / "hi.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=3840x2160:end_scale=0.05",
            "-frames:v",
            "1",
            "-update",
            "1",
            png,
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            "25",
            "-i",
            png,
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-crf",
            "8",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            src,
        ],
        check=True,
    )  # fmt: skip  (a still held as video: every frame is the same, so no frame of another time can be compared by mistake)
    fx = effects.Applied(
        "camera", {"waypoints": [{"t": 0, "zoom": 2}]}
    )  # held at 2x: the window is exactly the middle 1920x1080
    out720 = render.Output(height=720, crf=0, preset="ultrafast")
    made = render.render([render.Cut(src, Span.of(0, 2), effects=(fx,))], tmp_path / "cam.mp4", output=out720)
    assert (made.width, made.height) == (1280, 720)
    used = made.cuts[0]["camera"]
    assert used["used_min"] == 0.5 and used["moves"][0]["needed_source_height"] == 1440  # noqa: PT018
    # The same render of the same pixels, cut out of the source beforehand and so with nothing to get wrong, and of the
    # whole frame with the zoom made after the fit: the camera must be next to the first and clear of the second.
    window = str(tmp_path / "window.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src,
            "-vf",
            "crop=1920:1080:960:540",
            "-c:v",
            "libx264",
            "-crf",
            "8",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            window,
        ],
        check=True,
    )
    render.render([render.Cut(window, Span.of(0, 2))], tmp_path / "truth.mp4", output=out720)
    render.render([render.Cut(src, Span.of(0, 2))], tmp_path / "whole.mp4", output=out720)
    frame = lambda name: str(tmp_path / name)  # noqa: E731
    for name in ("cam", "truth", "whole"):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(tmp_path / f"{name}.mp4"),
                "-vf",
                "select=eq(n\\,10)",
                "-frames:v",
                "1",
                "-update",
                "1",
                frame(f"{name}.png"),
            ],
            check=True,
        )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            frame("whole.png"),
            "-vf",
            "crop=640:360:320:180,scale=1280:720",
            "-update",
            "1",
            frame("post.png"),
        ],
        check=True,
    )
    assert (
        _psnr(frame("cam.png"), frame("truth.png")) > 36
    )  # the camera is the pre-cropped picture, to within an encode
    assert _psnr(frame("post.png"), frame("truth.png")) + 6 < _psnr(
        frame("cam.png"), frame("truth.png")
    )  # zoom after the fit is soft


@needs_ffmpeg
def test_a_slow_handheld_move_is_smooth_frame_to_frame(tmp_path):
    src = str(tmp_path / "t.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=25", "-t", "2", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", src],
        check=True,
    )  # fmt: skip
    fx = effects.Applied(
        "camera",
        {
            "waypoints": [{"t": 0, "cx": 0.4, "zoom": 1.5, "ease": "linear"}, {"t": 1, "cx": 0.5, "zoom": 1.5}],
            "shake": 0.6,
        },
        seed=3,
    )
    made = render.render([render.Cut(src, Span.of(0, 2), effects=(fx,))], tmp_path / "o.mp4")
    assert made.frames == 50 and made.cuts[0]["camera"]["used_min"] < 0.7  # noqa: PT018
    md5s = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp_path / "o.mp4"), "-map", "0:v", "-f", "framemd5", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    sums = [line.split(",")[-1].strip() for line in md5s.splitlines() if line and not line.startswith("#")]
    assert len(set(sums)) == len(sums)  # the picture changes on every frame: no frame repeated, no stepping in blocks


def test_a_summary_of_a_camera_that_starts_late_reports_each_waypoint_in_the_items_own_frames():
    fx = effects.Applied("camera", PUSH, start=Fraction(1), end=Fraction(3))
    s = effects.make_schedule(fx, Fraction(4), R25)
    paths = camera.summary(s, 3840, 2160, 1280, 720)["path"]
    assert [round(p["w"], 2) for p in paths] == [1.0, 0.5]  # the first waypoint is the wide one, not the last window


def test_the_filters_give_a_narrow_source_the_output_shape_before_they_zoom_it():
    s = sched({"waypoints": [{"t": 0, "zoom": 1}]})
    tape = camera.video_filters(s, 768, 576, 1280, 720)
    assert any(f.startswith("pad=") for f in tape)  # 4:3 into 16:9: bars either side, never reached by the window
    wide = camera.video_filters(s, 3840, 1080, 1280, 720)
    assert any(f.startswith("pad=") for f in wide)  # a wider source gets bars above and below
    assert not any(f.startswith("pad=") for f in camera.video_filters(s, 3840, 2160, 1280, 720))


@needs_ffmpeg
def test_a_tape_shaped_source_is_cropped_and_not_stretched_to_the_output(tmp_path):
    def make(name: str, vf: str, size: str) -> str:
        path = str(tmp_path / name)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={size}:r=25:d=1",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-crf",
                "8",
                "-pix_fmt",
                "yuv420p",
                path,
            ],
            check=True,
        )
        return path

    first = make("first.mp4", "null", "1280x720")  # makes the output 16:9 at 720p; the tape is the second cut
    tape = make("tape.mp4", "null", "768x576")
    window = str(tmp_path / "window.mp4")  # the middle 16:9 of the 4:3 frame, as the camera at zoom 1 should show it
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            tape,
            "-vf",
            "crop=768:432:0:72",
            "-c:v",
            "libx264",
            "-crf",
            "8",
            "-pix_fmt",
            "yuv420p",
            window,
        ],
        check=True,
    )
    fx = effects.Applied("camera", {"waypoints": [{"t": 0, "zoom": 1}]})
    out = render.Output(height=720, crf=0, preset="ultrafast")
    one = render.Cut(first, Span.of(0, 1))
    render.render([one, render.Cut(tape, Span.of(0, 1), effects=(fx,))], tmp_path / "cam.mp4", output=out)
    render.render([one, render.Cut(window, Span.of(0, 1))], tmp_path / "truth.mp4", output=out)
    for name in ("cam", "truth"):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(tmp_path / f"{name}.mp4"),
                "-vf",
                "select=eq(n\\,30)",
                "-frames:v",
                "1",
                "-update",
                "1",
                str(tmp_path / f"{name}.png"),
            ],
            check=True,
        )
    assert (
        _psnr(str(tmp_path / "cam.png"), str(tmp_path / "truth.png")) > 30
    )  # a picture stretched from 4:3 would be far from it


@needs_ffmpeg
def test_two_cameras_on_one_cut_are_refused(tmp_path):
    src = str(tmp_path / "x.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=25:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            src,
        ],
        check=True,
    )
    two = (effects.Applied("camera", PUSH), effects.Applied("camera", {"shake": 0.3}))
    with pytest.raises(ValueError, match="one camera"):
        render.render([render.Cut(src, Span.of(0, 1), effects=two)], tmp_path / "o.mp4")


# --- a measured clip's motion, and roll ------------------------------------------------------------------------------


def _track(n: int = 50, rate: float = 25.0, **kw) -> dict:
    return {
        "rate": rate,
        "dx": [0.01 * math.sin(k / 3) for k in range(n)],
        "dy": [0.005 * math.cos(k / 4) for k in range(n)],
        **kw,
    }


def test_a_motion_track_is_checked_and_sampled_between_frames_and_looped():
    t = camera.MotionTrack(10, (0.0, 0.1, 0.0), (0.0, 0.0, 0.0), roll=(0.0, 2.0, 0.0))
    assert t.duration == 0.3 and t.peak() == (0.1, 0.0, 2.0)  # noqa: PT018
    assert t.at(0.05) == pytest.approx((0.05, 0.0, 0.0, 1.0))  # half way between two frames
    assert t.at(0.2, "hold")[0] == 0.0 and t.at(0.3, "hold")[0] == 0.0  # noqa: PT018
    assert t.at(0.2, "wrap")[0] == pytest.approx(t.at(0.0)[0]) and t.at(0.3, "mirror")[0] == pytest.approx(t.at(0.1)[0])  # noqa: PT018
    assert t.at(0.15, "mirror")[0] == pytest.approx(t.at(0.25, "mirror")[0])  # back and forth about the end
    for bad, match in (
        ({"rate": 0}, "rate"),
        ({"dx": [0.0]}, "between 2 and"),
        ({"dy": [0.0, 0.0]}, "dy has 2 values but dx has 3"),
        ({"dy": []}, "dy has 0 values but dx has 3"),
        ({"dx": [0.0, 0.0, 0.9]}, "dx must be numbers between"),
        ({"roll": [0, 0, 99]}, "roll must be numbers between"),
        ({"zoom": [0, 0]}, "zoom has 2 values"),
    ):
        with pytest.raises(ValueError, match=match):
            camera.MotionTrack(**{"rate": 10, "dx": (0.0, 0.0, 0.0), "dy": (0.0, 0.0, 0.0)} | bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="needs rate, dx and dy"):
        CameraParams.from_json({"motion": {"rate": 25}})
    with pytest.raises(ValueError, match="must be an object"):
        CameraParams.from_json({"motion": 3})


def test_shake_only_takes_the_deliberate_pan_out_of_a_track():
    n = 100
    pan = [0.2 * k / n for k in range(n)]  # a steady drift
    shake = [0.004 * math.sin(k * 1.3) for k in range(n)]
    t = camera.shake_only(
        camera.MotionTrack(25, tuple(p + s for p, s in zip(pan, shake, strict=True)), (0.0,) * n), 0.5
    )
    assert max(abs(v) for v in t.dx[10:-10]) < 0.01  # the 0.2 drift is gone, the wobble stays
    assert max(abs(v) for v in t.dx[10:-10]) > 0.002


def test_a_clips_motion_moves_the_window_the_other_way_and_the_gain_scales_it():
    p = {"motion": _track(), "motion_gain": 1.0}
    s = sched(p, 2)
    base = sched({"motion": _track(), "motion_gain": 0.0}, 2)
    assert set(base.curves["cx"]) == {0.5}  # no gain, no movement
    track = camera.MotionTrack.__call__(**_track())
    for k in (3, 10, 31):
        assert s.curves["cx"][k] - 0.5 == pytest.approx(-track.at(k / 25)[0], abs=1e-5)
    half = sched({"motion": _track(), "motion_gain": 0.5}, 2)
    assert (max(half.curves["cx"]) - min(half.curves["cx"])) == pytest.approx(
        (max(s.curves["cx"]) - min(s.curves["cx"])) / 2, rel=0.02
    )
    assert min(s.curves["zoom"]) > 1.0  # room to move, so the window is never pushed back from an edge
    late = sched({"motion": _track(), "motion_start": 1.0}, 2)
    assert late.curves["cx"][0] - 0.5 == pytest.approx(-track.at(1.0)[0], abs=1e-5)
    assert any(e.kind == "motion" for e in s.events)


def test_the_window_follows_the_track_without_leaving_the_frame():
    s = sched({"motion": _track(200)}, 8)
    for x, y, w, h in camera.windows(s, 1920, 1080, 1280, 720):
        assert x >= 0 and y >= 0 and x + w <= 1920 + 1e-6 and y + h <= 1080 + 1e-6  # noqa: PT018


def test_handheld_roll_and_a_clips_roll_are_a_curve_with_room_for_the_tilt():
    s = sched({"shake": 1.0, "shake_roll": 1.0}, 4)
    roll = s.curves["roll"]
    assert 0.1 < max(map(abs, roll)) <= 1.0 and min(s.curves["zoom"]) > 1.0 + 0.05  # noqa: PT018
    none = sched({"shake": 1.0, "shake_roll": 0.0}, 4)
    assert set(none.curves["roll"]) == {0.0}
    clip = sched({"motion": _track(roll=[0.5] * 50)}, 2)
    assert set(clip.curves["roll"]) == {0.5}
    assert any(f.startswith("rotate=") for f in camera.video_filters(s, 1920, 1080, 1280, 720))
    assert not any(f.startswith("rotate=") for f in camera.video_filters(none, 1920, 1080, 1280, 720))


@needs_ffmpeg
def test_a_tilted_handheld_picture_never_shows_a_corner_of_black(tmp_path):
    src = str(tmp_path / "white.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=1280x720:r=25:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            src,
        ],
        check=True,
    )
    fx = effects.Applied(
        "camera",
        {"shake": 1.0, "shake_roll": 3.0, "motion": _track(60, roll=[2.0 * math.sin(k / 5) for k in range(60)])},
        seed=2,
    )
    render.render([render.Cut(src, Span.of(0, 2), effects=(fx,))], tmp_path / "o.mp4")
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(tmp_path / "o.mp4"),
            "-vf",
            "crop=8:8:0:0,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    assert len(raw) == 50 * 64
    assert min(raw) > 200  # the top left corner is white in every frame: the zoom left room for the tilt


def test_slices_of_an_item_join_into_the_whole_item_frame_for_frame():
    item = {
        "waypoints": [{"t": 0, "zoom": 1}, {"t": 0.5, "cx": 0.7, "zoom": 2.5}, {"t": 1, "cx": 0.4, "zoom": 1.5}],
        "shake": 0.8,
        "shake_roll": 1.0,
        "motion": _track(300),
    }
    whole = effects.make_schedule(effects.Applied("camera", item, 5), Fraction(8), R25)
    at = Fraction(0)
    for length in (Fraction(3), Fraction(88, 25), Fraction(37, 25)):  # three shots, 8 seconds in all, cut on frames
        part = effects.make_schedule(
            effects.Applied("camera", camera.slice_params(item, Fraction(8), at, at + length), 5), length, R25
        )
        k0 = round(at * 25)
        for name in ("cx", "cy", "zoom", "roll"):
            got, want = part.curves[name], whole.curves[name][k0 : k0 + len(part.curves[name])]
            assert max(abs(a - b) for a, b in zip(got, want, strict=True)) < 2e-4, name
        at += length
    with pytest.raises(ValueError, match="not inside"):
        camera.slice_params(item, Fraction(8), Fraction(7), Fraction(9))
    with pytest.raises(ValueError, match="must start"):
        CameraParams.from_json({"slice_from": 0.6, "slice_to": 0.4})


def test_a_camera_adds_no_sound_filters_and_a_bad_list_is_a_sentence_not_a_type_error():
    s = sched(PUSH)
    assert effects.audio_filters(s, "unused") == [] and not effects.has_sound(s)  # noqa: PT018
    for bad in ({"motion": {"rate": 25, "dx": 5, "dy": [0, 0]}}, {"waypoints": 5}):
        with pytest.raises(ValueError, match="must be a list"):
            CameraParams.from_json(bad)


def test_a_motion_peak_is_followed_exactly_not_clamped_at_the_edge_of_the_picture():
    n = 50
    shift = tuple(0.1 * math.sin(i / n * 2 * math.pi) for i in range(n))
    track = camera.MotionTrack(25, shift, (0.0,) * n)
    s = sched({"motion": track, "motion_gain": 1.0}, 2)
    wins = camera.windows(s, 1920, 1080, 1920, 1080)  # a window as wide as it can be: the room has to come from zoom
    for (x, _, w, _), cx in zip(wins, s.curves["cx"], strict=True):
        assert (
            abs(x - (cx * 1920 - w / 2)) < 0.01
        )  # the centre is where the track put it; the frame did not push it back


def test_a_long_noisy_zoom_is_written_coarser_not_refused():
    n = 500
    zoom = tuple(0.3 * (-1) ** i for i in range(n))  # a zoom that never settles, 20 seconds at 25 fps
    s = sched({"motion": camera.MotionTrack(25, (0.0,) * n, (0.0,) * n, zoom=zoom)}, 20)
    assert camera.video_filters(s, 1920, 1080, 1280, 720)
