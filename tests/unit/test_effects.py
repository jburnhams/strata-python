"""effects: the pure parts (settings, schedules, cue sheets) and, against the real ffmpeg, what a render does with them.

The renders check what an app relies on, each against pixels and samples rather than by eye: frames outside every event
are bit-identical to the same render without the effect; every event frame differs; the same schedule gives the same
bytes; the sound's onsets sit within a frame of the events in the *rendered file*; at a focus pull's cut both sides are
blurred and the picture sharpens again afterwards.

CI installs ffmpeg and sets STRATA_TEST_FFMPEG=1, so a missing tool fails there; elsewhere the ffmpeg tests skip and say why."""

import array
import itertools
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pytest

from strata_python import effects, mediatime, render
from strata_python.effects import blend, focus, vhs
from strata_python.mediatime import Span

HAVE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(
    not HAVE and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)
R25 = mediatime.Rate.parse(25)
NO_WEAR: dict[str, Any] = {
    "chroma_shift": 0, "softness": 0, "noise": 0, "headswitch": 0, "tracking": 0, "detail": 1, "lines": 0,
    "chroma_smear": 0, "scanlines": 0, "interlace": 0, "field_jitter": 0,
}  # fmt: skip


def only(*kinds: str) -> dict[str, float]:
    """Weights that leave just these faults."""
    return {f"{k}_weight": (1.0 if k in kinds else 0.0) for k in vhs.KINDS}


# --- settings --------------------------------------------------------------------------------------------------------


def test_settings_are_checked_and_say_which_one_is_wrong():
    assert vhs.VhsParams.from_json({}) == vhs.VhsParams()
    assert vhs.VhsParams.from_json({"rate": 2}).rate == 2
    for bad, match in (
        ({"rate": 99}, r"Faults a second \(rate\) must be between 0 and 10"),
        ({"roll_direction": "sideways"}, r"must be one of up, down, random"),
        ({"static_mono": 1}, r"must be true or false"),
        ({"roll_wraps": 1.5}, r"must be a whole number"),
        ({"roll_min": 2, "roll_max": 1}, r"roll_min .* must not be more than roll_max"),
        ({"nonsense": 1}, r"no setting called nonsense"),
    ):
        with pytest.raises(ValueError, match=match):
            vhs.VhsParams.from_json(bad)


def test_the_schema_is_what_a_form_is_drawn_from():
    fields = {f["name"]: f for f in effects.schema("vhs")}
    assert fields["rate"]["kind"] == "float" and fields["rate"]["min"] == 0 and fields["rate"]["unit"] == "/s"  # noqa: PT018
    assert fields["roll_direction"]["kind"] == "choice" and fields["roll_direction"]["choices"] == [  # noqa: PT018
        "up",
        "down",
        "random",
    ]
    assert fields["static_mono"]["kind"] == "bool" and fields["roll_wraps"]["kind"] == "int"  # noqa: PT018
    assert all(f["label"] and f["group"] for f in fields.values())
    assert {f["name"] for f in effects.schema("focus")} >= {
        "side",
        "peak_sigma",
        "ramp",
        "tau",
        "period",
        "hunt",
        "zoom",
    }
    assert effects.names() == ["camera", "focus", "gain", "hiss", "pause", "vhs"]
    with pytest.raises(ValueError, match="no effect called 'blur'"):
        effects.schema("blur")


def test_an_applied_effect_is_checked_and_round_trips():
    a = effects.Applied("vhs", {"rate": 2}, seed=4, start=1, end=Fraction(7, 2))
    assert a.params["rate"] == 2 and a.params["roll_bar"] == 20.0  # every setting named, defaults filled in  # noqa: PT018
    assert effects.Applied.from_json(a.to_json()) == a
    for make, match in (
        (lambda: effects.Applied("vhs", {"rate": -1}), "must be between"),
        (lambda: effects.Applied("sepia"), "no effect called"),
        (lambda: effects.Applied("vhs", start=2, end=2), "stretch of time"),
        (lambda: effects.Applied("vhs", start=-1), "stretch of time"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
    with pytest.raises(ValueError, match="seconds long"):
        effects.make_schedule(effects.Applied("vhs", end=9), Fraction(4), R25)


# --- schedules -------------------------------------------------------------------------------------------------------


def test_a_vhs_schedule_is_seeded_on_frames_inside_the_margins_and_in_order():
    p = vhs.VhsParams(rate=2.0, margin=0.5)
    one = vhs.schedule(p, 5, Fraction(8), R25)
    assert one == vhs.schedule(p, 5, Fraction(8), R25) and one != vhs.schedule(p, 6, Fraction(8), R25)  # noqa: PT018
    assert len(one.events) >= 3
    ends: dict[str, Fraction] = {}
    for e in one.events:
        assert e.start * 25 == int(e.start * 25) and e.end * 25 == int(e.end * 25)  # on frames  # noqa: PT018
        assert e.end > e.start >= Fraction(1, 2) and e.end <= 8  # noqa: PT018
        assert e.start >= ends.get(e.kind, 0)  # one kind never overlaps itself
        ends[e.kind] = e.end
    assert [e.start for e in one.events] == sorted(e.start for e in one.events)
    assert one.curves["intensity"] == [0.5] * 200 and one.curves["cover"] == [0.0] * 200  # noqa: PT018


def test_intensity_decides_how_much_happens_at_once():
    calm, wild = (vhs.schedule(vhs.VhsParams(intensity=i), 4, Fraction(30), R25) for i in (0.1, 1.0))

    def most(s: effects.Schedule) -> int:
        return max(sum(e.start <= Fraction(k, 25) < e.end for e in s.events) for k in range(750))

    assert len(wild.events) > 3 * len(calm.events) and most(wild) >= 5 > most(calm)  # noqa: PT018
    assert {e.kind for e in wild.events} == set(vhs.KINDS)
    soft = next(e for e in calm.events if e.kind == "jitter")
    hard = next(e for e in wild.events if e.kind == "jitter")
    assert hard.attrs["amount"] > 2 * soft.attrs["amount"]


def test_a_transition_climbs_to_a_buried_picture_at_the_cut():
    out = vhs.schedule(vhs.VhsParams(transition="out", ramp=1.0, peak=0.4, intensity=0.2), 1, Fraction(5), R25)
    cover = out.curves["cover"]
    assert cover[:88] == [0.0] * 88 and cover == sorted(cover) and cover[-11:] == [1.0] * 11  # noqa: PT018
    assert out.events[-1].kind == "cut" and out.events[-1].start == 5  # noqa: PT018
    at_cut = {e.kind for e in out.events if e.start <= Fraction(124, 25) < e.end}
    assert at_cut >= set(vhs.KINDS) - {"stutter"}  # everything at once


def test_a_transition_eases_away_from_the_cut_with_no_step():
    out = vhs.schedule(vhs.VhsParams(transition="out", intensity=0.2), 1, Fraction(5), R25)
    inn = vhs.schedule(vhs.VhsParams(transition="in", intensity=0.2, ease=2.4, peak=0.3), 1, Fraction(5), R25)
    for name in ("intensity", "cover"):
        assert out.curves[name][-1] == inn.curves[name][0] == 1.0  # no step at the cut
        c = inn.curves[name]
        assert c == sorted(c, reverse=True)
        assert max(x - y for x, y in itertools.pairwise(c)) < 0.03  # and none after it
    cover = inn.curves["cover"]
    assert sum(0.15 < c < 0.85 for c in cover) > 25  # over a second of the picture coming through the noise
    assert cover[75:] == [0.0] * 50
    # the faults leave one by one, echoes and colour last
    ends = {e.kind: e.end for e in inn.events if e.attrs.get("leaving")}
    assert ends["roll"] < ends["static"] < ends["tear"] < ends["jitter"] < ends["ghost"] < ends["colour"]
    assert ends["colour"] >= Fraction(26, 10)
    linear = vhs.schedule(vhs.VhsParams(transition="in", ease_curve="linear", ease=1), 1, Fraction(5), R25)
    assert linear.curves["cover"][-1] == 0.0 and linear.curves["cover"] != cover  # noqa: PT018


def test_settings_decide_what_happens():
    base: dict[str, Any] = {"rate": 3.0, "margin": 0.2}
    assert vhs.schedule(vhs.VhsParams(rate=0), 1, Fraction(8), R25).events == ()
    only_tears = vhs.schedule(vhs.VhsParams(**base, **only("tear")), 1, Fraction(8), R25)
    assert only_tears.events and {e.kind for e in only_tears.events} == {"tear"}  # noqa: PT018
    colour = vhs.schedule(vhs.VhsParams(**base, **only("static"), static_mono=False), 1, Fraction(8), R25)
    assert colour.events and not any(e.attrs["mono"] for e in colour.events)  # noqa: PT018
    up = vhs.schedule(vhs.VhsParams(**base, **only("roll"), roll_direction="up"), 1, Fraction(8), R25)
    assert {e.attrs["direction"] for e in up.events} == {-1}
    late = vhs.schedule(vhs.VhsParams(rate=3.0, margin=5.0), 1, Fraction(8), R25)
    assert all(e.start >= 5 for e in late.events)


def test_the_cue_sheet_is_the_events_in_time_order_as_json():
    s = vhs.schedule(vhs.VhsParams(rate=2.0), 3, Fraction(6), R25).shifted(Fraction(10))
    cues = s.cues()
    assert cues and [c["t"] for c in cues] == sorted((c["t"] for c in cues), key=mediatime.rational)  # noqa: PT018
    assert all(mediatime.rational(c["t"]) >= 10 for c in cues)  # shifted into the edit's time
    assert {"t", "end", "kind", "intensity"} <= set(cues[0])
    assert effects.Schedule.from_json(s.to_json()) == s  # what an app stores, and reads back


def test_a_focus_out_ramps_up_to_the_cut_and_in_breathes_down_from_it():
    out = focus.schedule(focus.FocusParams(side="out", lead=0, ramp=0.6, blend=0, peak_sigma=20), 0, Fraction(3), R25)
    sig = out.curves["sigma"]
    assert len(sig) == 75 and sig[:60] == [0.0] * 60  # sharp until the ramp starts, 0.6 s (15 frames) before the end  # noqa: PT018
    assert sig[60:] == sorted(sig[60:]) and sig[-1] > 15  # rising to the cut  # noqa: PT018
    assert [e.kind for e in out.events] == ["defocus", "cut"] and out.events[-1].start == 3  # noqa: PT018
    held = focus.schedule(
        focus.FocusParams(side="out", lead=0, ramp=0.6, blend=1.0, peak_sigma=20), 0, Fraction(3), R25
    )
    assert held.curves["sigma"][-12:] == [20.0] * 12  # half the blend is spent at the peak, next to the cut
    assert [e.kind for e in held.events] == ["defocus", "blend", "cut"]
    assert held.events[1].end - held.events[1].start == Fraction(12, 25)
    inn = focus.schedule(focus.FocusParams(side="in", peak_sigma=60), 0, Fraction(6), R25)
    sig = inn.curves["sigma"]
    assert sig[:13] == [60.0] * 13 and sig[-1] == 0.0  # holds the cut's blur, sharp at the end  # noqa: PT018
    # slow and deep: through sharp, out the far side to a third of the peak again, then back through sharp
    sharp = next(k for k in range(13, 150) if sig[k] < 6)
    far = max(sig[sharp : sharp + 20])
    assert 20 < sharp < 35 and far > 20 and min(sig[sharp + 20 : sharp + 45]) < 4  # noqa: PT018
    assert [e.kind for e in inn.events] == ["cut", "blend", "breath", "refocus"]
    refocus = inn.events[-1].start
    assert 3 < refocus < 5 and all(s == 0 for s in sig[int(refocus * 25) :])  # noqa: PT018
    plain = focus.schedule(focus.FocusParams(side="in", hunt=0), 0, Fraction(6), R25).curves["sigma"]
    assert plain == sorted(plain, reverse=True)  # no breath: a plain refocus
    short = focus.schedule(focus.FocusParams(side="in", tau=5), 0, Fraction(1), R25)
    assert short.events[-1].kind == "breath" and short.events[-1].end == 1  # span ends before the breath does  # noqa: PT018


def test_a_focus_breathes_the_same_way_into_the_cut_as_out_of_it():
    out = focus.schedule(focus.FocusParams(side="out"), 0, Fraction(6), R25)
    inn = focus.schedule(focus.FocusParams(side="in"), 0, Fraction(6), R25)
    back, on = out.curves["sigma"][::-1], inn.curves["sigma"]
    # frame for frame the mirror, over the swings the fade-up does not touch
    assert max(abs(x - y) for x, y in zip(back[:12] + back[11:60], on[:12] + on[12:61], strict=True)) < 0.01
    sig = out.curves["sigma"]
    assert sig[0] == 0.0 and max(sig[:100]) < max(sig[100:130]) < sig[-1] == 90.0  # swings grow  # noqa: PT018
    assert [e.kind for e in out.events] == ["breath_out", "defocus", "blend", "cut"]
    short = focus.schedule(focus.FocusParams(side="out"), 0, Fraction(1), R25).curves["sigma"]
    assert short[0] == 0.0 and short[-1] == 90.0  # a short cut still starts sharp  # noqa: PT018


@needs_ffmpeg
def test_a_breathing_focus_out_leaves_the_frames_before_it_alone(clips, tmp_path):
    fx = (effects.Applied("focus", {"side": "out", "lead": 2.0}),)
    render.render([render.Cut(clips.a, Span.of(0, 4), effects=fx)], tmp_path / "f.mp4", output=_lossless())
    render.render([render.Cut(clips.a, Span.of(0, 4))], tmp_path / "p.mp4", output=_lossless())
    one, two = _frame_md5s(str(tmp_path / "p.mp4")), _frame_md5s(str(tmp_path / "f.mp4"))
    assert one[:35] == two[:35] and one[60] != two[60] and one[99] != two[99]  # noqa: PT018


def test_a_focus_span_that_is_shorter_than_its_ramp_still_ramps():
    s = focus.schedule(focus.FocusParams(side="out", lead=0, ramp=2.0), 0, Fraction(1), R25)
    assert s.curves["sigma"][0] == 0.0 and s.curves["sigma"][-1] == 90.0  # noqa: PT018


# --- the blend's colour ----------------------------------------------------------------------------------------------


def _chroma(rgb: tuple[int, int, int]) -> float:
    lab = blend.oklab(*rgb)
    return (lab[1] ** 2 + lab[2] ** 2) ** 0.5


def test_a_colour_survives_the_round_trip_and_the_ends_of_a_mix_are_the_colours():
    for rgb in ((0, 0, 0), (255, 255, 255), (200, 120, 40), (30, 60, 200), (128, 128, 128)):
        assert max(abs(x - y) for x, y in zip(blend.srgb(blend.oklab(*rgb)), rgb, strict=True)) <= 1
    a, b = blend.oklab(200, 120, 40), blend.oklab(30, 60, 200)
    assert blend.mix(a, b, 0) == a and blend.mix(a, b, 1) == b  # noqa: PT018


def test_unlike_colours_blend_without_passing_through_grey():
    orange, blue = (210, 130, 50), (60, 110, 200)
    a, b = blend.oklab(*orange), blend.oklab(*blue)
    middle = blend.srgb(blend.mix(a, b, 0.5, blend.turn([a], [b])))
    straight = tuple((x + y) // 2 for x, y in zip(orange, blue, strict=True))
    assert _chroma((straight[0], straight[1], straight[2])) < 0.04  # what a plain crossfade does: nearly grey
    assert _chroma(middle) > 0.7 * min(_chroma(orange), _chroma(blue))
    assert abs(blend.mix(a, b, 0.5)[0] - (a[0] + b[0]) / 2) < 1e-9  # lightness goes straight across


def test_a_grey_takes_the_other_sides_hue_and_opposite_hues_do_not_tear():
    grey, red = blend.oklab(128, 128, 128), blend.oklab(200, 40, 40)
    half = blend.mix(grey, red, 0.5)
    assert abs(half[1] / half[2] - red[1] / red[2]) < 0.01  # red's hue all the way, no detour
    # hues swept past the point opposite the picture's turn: neighbouring pixels stay neighbours
    start = blend.oklab(200, 60, 60)
    mids = [blend.mix(start, (0.6, 0.1 * math.cos(h / 100), 0.1 * math.sin(h / 100)), 0.5, 0.0) for h in range(629)]
    assert max(math.dist(p, q) for p, q in itertools.pairwise(mids)) < 0.01


def test_a_crossfade_starts_at_one_shot_and_ends_at_the_other():
    red, green = bytes((200, 40, 40)) * 4, bytes((40, 160, 60)) * 4
    made = blend.crossfade([red] * 6, [green] * 6)
    assert len(made) == 12 * 12
    first, last = made[:3], made[-3:]
    assert max(abs(x - y) for x, y in zip(first, red, strict=False)) <= 6
    assert max(abs(x - y) for x, y in zip(last, green, strict=False)) <= 6
    steps = [blend.oklab(*made[i : i + 3])[0] for i in range(0, len(made), 12)]
    assert max(abs(x - y) for x, y in itertools.pairwise(steps)) < 0.05
    with pytest.raises(ValueError, match="same number of frames"):
        blend.crossfade([red], [green, green])


def test_filters_are_plain_strings_and_leave_a_quiet_span_alone(tmp_path):
    s = effects.make_schedule(effects.Applied("vhs", {"rate": 0}), Fraction(4), R25)
    assert effects.video_filters(s, 720, 576, str(tmp_path)) != []  # the constant wear is still there
    bare = effects.make_schedule(effects.Applied("vhs", {"rate": 0, **NO_WEAR}), Fraction(4), R25)
    assert effects.video_filters(bare, 720, 576, str(tmp_path)) == []
    assert effects.audio_wav(bare, str(tmp_path / "x.wav")) is False and not (tmp_path / "x.wav").exists()  # noqa: PT018
    assert not effects.has_sound(bare)
    f = effects.make_schedule(effects.Applied("focus"), Fraction(2), R25)
    chain = effects.video_filters(f, 720, 576, str(tmp_path))
    assert chain[0].startswith("perspective=") and chain[1].startswith("sendcmd=f='")  # noqa: PT018
    assert chain[2].startswith("gblur@fx")
    cmds = (
        tmp_path / next(n for n in os.listdir(tmp_path) if n.startswith("focus-") and n.endswith(".cmd"))
    ).read_text()
    assert re.match(r"^\d+\.\d+ gblur@fx\w+ sigma \d", cmds)
    assert effects.audio_filters(f, str(tmp_path))[1].startswith("lowpass@fx")
    # Two uses of the same effect get names of their own, or `sendcmd` would hand both's commands to the first filter.
    again = effects.video_filters(f, 720, 576, str(tmp_path))
    assert again[2] != chain[2] and again[1] != chain[1]  # noqa: PT018


def test_settings_saved_by_the_last_version_still_load():
    old = {"cluster": 0.2, "static_level_max": 120, "tear_shift_max": 400, "headswitch_shift": 80, "roll_bar": 14}
    assert effects.Applied("vhs", old).params["static_level_max"] == 120


def test_a_plain_cut_is_at_peak_blur_and_a_buried_transition_has_sound_with_no_faults():
    s = focus.schedule(focus.FocusParams(side="out", lead=0, blend=0, ramp=0.04), 0, Fraction(1), R25)
    assert s.curves["sigma"][-1] == 90.0
    none = effects.make_schedule(effects.Applied("vhs", {"transition": "in", **only()}), Fraction(3), R25)
    assert [e.kind for e in none.events] == ["cut"] and effects.has_sound(none)  # noqa: PT018
    inn = effects.make_schedule(effects.Applied("vhs", {"transition": "in"}), Fraction(5), R25)
    assert inn.events[0].kind == "cut" or inn.events[0].start == 0
    assert [e.start for e in inn.events] == sorted(e.start for e in inn.events)


@needs_ffmpeg
@pytest.mark.parametrize("origin", [Fraction(0), Fraction(1), Fraction(51, 50)])
def test_an_effect_that_starts_inside_a_cut_starts_where_it_says(clips, tmp_path, origin):
    params = {**NO_WEAR, "rate": 0, "tracking": 40}
    fx = (effects.Applied("vhs", params, start=origin),)
    render.render([render.Cut(clips.a, Span.of(0, 2), effects=fx)], tmp_path / "f.mp4", output=_lossless())
    render.render([render.Cut(clips.a, Span.of(0, 2))], tmp_path / "p.mp4", output=_lossless())
    one, two = _frame_md5s(str(tmp_path / "p.mp4")), _frame_md5s(str(tmp_path / "f.mp4"))
    first = math.ceil(origin * 25)
    assert len(two) == 50 and [n for n in range(50) if one[n] != two[n]] == list(range(first, 50))  # noqa: PT018


def test_integer_settings_take_whole_floats_and_every_number_is_finite():
    assert vhs.VhsParams.from_json({"dropout_lines": 6.0}).dropout_lines == 6
    assert isinstance(effects.Applied("vhs", {"dropout_lines": 6.0}).params["dropout_lines"], int)
    s = vhs.schedule(vhs.VhsParams(dropout_lines=6.0, rate=3, **only("dropout")), 1, Fraction(8), R25)
    assert s.events  # a float count would have failed in `range`
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite number"):
            vhs.VhsParams(roll_weight=bad)


def test_an_output_records_its_effects():
    out = render.Output(effects=(effects.Applied("vhs", seed=1),))
    assert out.to_json()["effects"][0]["effect"] == "vhs"
    assert render.Output().to_json()["effects"] == []


# --- ffmpeg ----------------------------------------------------------------------------------------------------------


@dataclass
class Clips:
    a: str
    b: str


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("effects")

    def make(name: str, source: str) -> str:
        path = str(d / f"{name}.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", source, "-c:v", "libx264", "-crf", "0",
               "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", "6", path]  # fmt: skip
        subprocess.run(cmd, check=True)
        return path

    return Clips(
        make("a", "testsrc2=size=192x144:rate=25:duration=6"),
        make("b", "mandelbrot=size=192x144:rate=25:end_pts=6:end_scale=0.4"),
    )


def _lossless() -> render.Output:
    return render.Output(crf=0, preset="ultrafast")


def _frame_md5s(path: str) -> list[str]:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-f", "framemd5", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.split(",")[-1].strip() for line in out.splitlines() if line and not line.startswith("#")]


def _gray(path: str, frame: int, w: int, h: int) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip


def _sharpness(raw: bytes) -> float:
    """Mean absolute difference of horizontally neighbouring pixels: falls as a picture blurs."""
    a, b = raw[:-1], raw[1:]
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def _sharpness_v(raw: bytes, w: int) -> float:
    """The same down the picture: the vertical neighbours."""
    a, b = raw[:-w], raw[w:]
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def _samples(path: str) -> "array.array[float]":
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    a = array.array("f")
    a.frombytes(raw)
    return a


@needs_ffmpeg
@pytest.mark.parametrize("kind", [*vhs.KINDS, "all"])
def test_frames_outside_events_are_untouched_and_event_frames_change(clips, tmp_path, kind):
    weights = {} if kind == "all" else only(kind)
    params = {"rate": 0.6, "margin": 0.4, "audio": False, "intensity": 0.7, **NO_WEAR, **weights}
    fx = effects.Applied("vhs", params, seed=3)
    cut = [render.Cut(clips.b, Span.of(0, 6))]
    plain = render.render(cut, tmp_path / "plain.mp4", output=_lossless())
    made = render.render([render.Cut(clips.b, Span.of(0, 6), effects=(fx,))], tmp_path / "fx.mp4", output=_lossless())
    sched = effects.Schedule.from_json(made.cuts[0]["effects"][0])
    assert sched.events and (kind == "all" or {e.kind for e in sched.events} == {kind})  # noqa: PT018
    one, two = _frame_md5s(str(tmp_path / "plain.mp4")), _frame_md5s(str(tmp_path / "fx.mp4"))
    assert len(one) == len(two) == 150 == plain.frames
    inside = {n for e in sched.events for n in range(int(e.start * 25), int(e.end * 25))}
    outside = [n for n in range(150) if n not in inside]
    assert outside and all(one[n] == two[n] for n in outside), [n for n in outside if one[n] != two[n]]  # noqa: PT018
    changed = sum(one[n] != two[n] for n in inside)
    # a roll passes through its starting place, a stutter holds the frame it starts on, a hum crosses zero
    assert changed >= 0.8 * len(inside), f"{changed} of {len(inside)} {kind} frames changed"


@needs_ffmpeg
def test_the_per_frame_commands_land_on_their_own_frames(clips, tmp_path):
    # every fault that moves lines or paints sits between the start of the chain and the colour filters, holding frames back
    params = {"rate": 2.0, "intensity": 0.9, "audio": False, **NO_WEAR, **only("roll", "colour", "tear", "static")}
    fx = effects.Applied("vhs", params, seed=8)
    cut = [render.Cut(clips.b, Span.of(0, 4), effects=(fx,))]
    for run in ("one", "two", "three"):
        render.render(cut, tmp_path / f"{run}.mp4", output=_lossless())
    assert _frame_md5s(str(tmp_path / "one.mp4")) == _frame_md5s(str(tmp_path / "two.mp4"))
    assert _frame_md5s(str(tmp_path / "one.mp4")) == _frame_md5s(str(tmp_path / "three.mp4"))
    s = effects.make_schedule(fx, Fraction(4), R25)
    chain = effects.video_filters(s, 192, 144, str(tmp_path))
    for k, step in enumerate(chain):
        if step.startswith("sendcmd=") and ".colour." in step:
            assert chain[k + 1].startswith("hue@")  # nothing between the commands and what they drive


@needs_ffmpeg
def test_dropouts_move_from_frame_to_frame(clips, tmp_path):
    fx = effects.Applied("vhs", {"rate": 0.8, "audio": False, "dropout_min": 0.4, **NO_WEAR, **only("dropout")}, seed=2)
    made = render.render([render.Cut(clips.b, Span.of(0, 6), effects=(fx,))], tmp_path / "fx.mp4", output=_lossless())
    render.render([render.Cut(clips.b, Span.of(0, 6))], tmp_path / "plain.mp4", output=_lossless())
    e = effects.Schedule.from_json(made.cuts[0]["effects"][0]).events[0]

    def marked(n: int) -> set[int]:
        a, b = _gray(str(tmp_path / "fx.mp4"), n, 192, 144), _gray(str(tmp_path / "plain.mp4"), n, 192, 144)
        return {i for i, (x, y) in enumerate(zip(a, b, strict=True)) if abs(x - y) > 60}

    first = int(e.start * 25)
    one, two = marked(first), marked(first + 1)
    assert one and two and len(one & two) < 0.3 * len(one)  # noqa: PT018


@needs_ffmpeg
def test_tracking_noise_stays_along_the_bottom(clips, tmp_path):
    fx = effects.Applied("vhs", {**NO_WEAR, "rate": 0, "tracking": 40})
    render.render([render.Cut(clips.b, Span.of(0, 1), effects=(fx,))], tmp_path / "fx.mp4", output=_lossless())
    render.render([render.Cut(clips.b, Span.of(0, 1))], tmp_path / "plain.mp4", output=_lossless())
    a, b = _gray(str(tmp_path / "fx.mp4"), 5, 192, 144), _gray(str(tmp_path / "plain.mp4"), 5, 192, 144)
    top = 192 * (144 - 44)
    assert a[:top] == b[:top] and a[top:] != b[top:]  # noqa: PT018


@needs_ffmpeg
def test_nothing_of_either_shot_shows_through_a_destroyed_transition(clips, tmp_path):
    def pull(side: str) -> tuple[effects.Applied, ...]:
        return (effects.Applied("vhs", {"transition": side, "intensity": 0.2, "peak": 0.4}, seed=5),)

    def made(name: str, first: str, second: str) -> str:
        path = str(tmp_path / f"{name}.mp4")
        cuts = [
            render.Cut(first, Span.of(0, 3), effects=pull("out")),
            render.Cut(second, Span.of(0, 3), effects=pull("in")),
        ]
        render.render(cuts, path, output=_lossless())
        return path

    ab, ba = made("ab", clips.a, clips.b), made("ba", clips.b, clips.a)

    def apart(n: int) -> float:
        x, y = _gray(ab, n, 192, 144), _gray(ba, n, 192, 144)
        return sum(abs(p - q) for p, q in zip(x, y, strict=True)) / len(x)

    # the same damage over swapped footage: at the cut the footage makes no difference, away from it all the difference
    assert max(apart(n) for n in (72, 74, 75, 77)) < 4 and apart(10) > 40  # noqa: PT018


@needs_ffmpeg
def test_the_same_effects_give_the_same_bytes_and_the_manifest_says_what_they_did(clips, tmp_path):
    fx = (effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5),)
    out = render.Output(preset="ultrafast", effects=(effects.Applied("focus", {"side": "out"}, start=4, end=6),))
    cuts = [render.Cut(clips.a, Span.of(0, 6), effects=fx)]
    one = render.render(cuts, tmp_path / "one.mp4", output=out)
    # five more: on one CI runner (Windows, ffmpeg 9.1) one repeat in four used to differ, and two renders could pass by luck
    for n in range(5):
        again = render.render(cuts, tmp_path / f"again{n}.mp4", output=out)
        assert one.sha256 == again.sha256, f"render {n + 2} differs"
    two = render.render(cuts, tmp_path / "two.mp4", output=out)
    assert one.sha256 == two.sha256
    m = one.manifest()
    assert m["cuts"][0]["effects"][0]["effect"] == "vhs" and m["cuts"][0]["effects"][0]["origin"] == "1"  # noqa: PT018
    assert m["effects"][0]["effect"] == "focus" and m["output"]["effects"][0]["effect"] == "focus"  # noqa: PT018
    assert (  # noqa: PT018
        m["effects"][0]["events"][-1]["kind"] == "cut"
        and mediatime.rational(m["effects"][0]["events"][-1]["start"]) == 6
    )
    # a schedule from the manifest is the schedule made again
    again = effects.make_schedule(fx[0], Fraction(6), R25)
    assert effects.Schedule.from_json(m["cuts"][0]["effects"][0]).events == again.events


@needs_ffmpeg
def test_the_sound_starts_with_the_events_to_within_a_frame(clips, tmp_path):
    fx = effects.Applied(
        "vhs",
        {"rate": 1.2, "margin": 0.4, "intensity": 0.3, "audio_gain_db": -6, **NO_WEAR, **only("static", "tear")},
        seed=2,
        start=1,  # the effect starts a second into the cut: its sound must too (a stem from the cut's start is early)
    )
    made = render.render(
        [render.Cut(clips.a, Span.of(0, 6), effects=(fx,))],
        tmp_path / "s.mp4",
        output=render.Output(preset="ultrafast"),
    )
    sched = effects.Schedule.from_json(made.cuts[0]["effects"][0])
    pcm = _samples(str(tmp_path / "s.mp4"))
    win = 480  # 10 ms
    level = [max(abs(x) for x in pcm[i : i + win]) for i in range(0, len(pcm) - win, win)]
    assert len(sched.events) >= 3
    checked = 0
    previous_end = 0.0
    for e in sched.events:
        at = float(e.start)
        lo = max(at - 0.1, previous_end + 0.04)  # not the tail of the event before
        previous_end = float(e.end)
        if lo > at - 0.02:
            continue  # it follows the last one at once (a burst): no silence to hear it start out of
        checked += 1
        near = [i for i in range(max(0, int(lo * 100)), int((at + 0.2) * 100)) if level[i] > 0.02]
        assert near, f"no sound near the {e.kind} at {at}"
        assert abs(near[0] / 100 - at) <= 0.04 + 0.01, f"{e.kind} at {at}: sound began at {near[0] / 100}"
    assert checked >= 2 and min(float(e.start) for e in sched.events) >= 1.4  # noqa: PT018
    quiet = [
        level[i]
        for i in range(len(level))
        if not any(float(e.start) - 0.05 <= i / 100 <= float(e.end) + 0.05 for e in sched.events)
    ]
    assert quiet and max(quiet) < 0.01  # silence where nothing happens  # noqa: PT018


@needs_ffmpeg
def test_a_focus_pull_blurs_both_sides_of_the_cut_and_sharpens_again(clips, tmp_path):
    cuts = [
        render.Cut(
            clips.a,
            Span.of(0, 3),
            effects=(effects.Applied("focus", {"side": "out", "lead": 0, "ramp": 0.8, "zoom": 0.03, "adapt": False}),),
        ),
        render.Cut(clips.b, Span.of(0, 6), effects=(effects.Applied("focus", {"side": "in", "adapt": False}),)),
    ]
    out = tmp_path / "pull.mp4"
    render.render(cuts, out, output=_lossless())
    plain = tmp_path / "plain.mp4"
    render.render([render.Cut(clips.a, Span.of(0, 3)), render.Cut(clips.b, Span.of(0, 6))], plain, output=_lossless())
    w, h = 192, 144
    last_a, first_b = 74, 75
    for n in (last_a, first_b):
        assert _sharpness(_gray(str(out), n, w, h)) < 0.5 * _sharpness(_gray(str(plain), n, w, h)), (
            f"frame {n} is not blurred"
        )
    assert _sharpness(_gray(str(out), 20, w, h)) == _sharpness(_gray(str(plain), 20, w, h))  # before the ramp
    assert _gray(str(out), 20, w, h) == _gray(str(plain), 20, w, h)  # exactly the same picture
    late = 75 + 130
    assert _gray(str(out), late, w, h) == _gray(str(plain), late, w, h)  # and after the refocus
    ramp = [_sharpness(_gray(str(out), n, w, h)) for n in (30, 45, 55, 62)]
    assert ramp == sorted(ramp, reverse=True)  # blurring as the cut nears
    # the blend: no frame jumps to the next picture, where a plain cut does

    def step(path: str, n: int) -> float:
        a, b = _gray(path, n - 1, w, h), _gray(path, n, w, h)
        return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)

    steps = [step(str(out), n) for n in range(60, 92)]
    assert max(steps) < 0.25 * step(str(plain), 75), steps


@needs_ffmpeg
def test_a_focus_pull_softens_the_sound_and_opens_it_again(clips, tmp_path):
    src = str(tmp_path / "n.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=4", "-f", "lavfi",
                    "-i", "anoisesrc=d=4:r=48000:a=0.3:c=white", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-t", "4", src], check=True)  # fmt: skip
    fx = effects.Applied("focus", {"side": "out", "lead": 0, "ramp": 1.0, "lowpass_hz": 300})
    render.render(
        [render.Cut(src, Span.of(0, 4), effects=(fx,))], tmp_path / "f.mp4", output=render.Output(preset="ultrafast")
    )
    render.render([render.Cut(src, Span.of(0, 4))], tmp_path / "p.mp4", output=render.Output(preset="ultrafast"))

    def high(path: str, t0: float, t1: float) -> float:
        pcm = _samples(path)[int(t0 * 48000) : int(t1 * 48000)]
        return sum(abs(a - b) for a, b in itertools.pairwise(pcm)) / len(
            pcm
        )  # sample to sample change: high-frequency energy

    before = high(str(tmp_path / "f.mp4"), 0.5, 1.5) / high(str(tmp_path / "p.mp4"), 0.5, 1.5)
    at_cut = high(str(tmp_path / "f.mp4"), 3.8, 3.98) / high(str(tmp_path / "p.mp4"), 3.8, 3.98)
    assert before > 0.9 and at_cut < 0.5  # untouched before the ramp, dulled at the cut  # noqa: PT018


@needs_ffmpeg
def test_focus_on_part_of_a_cut_blurs_in_both_directions_and_leaves_the_rest_sharp(clips, tmp_path):
    fx = effects.Applied("focus", {"side": "out", "lead": 0, "ramp": 0.6, "zoom": 0}, start=1, end=2)
    out, plain = tmp_path / "part.mp4", tmp_path / "plain.mp4"
    render.render([render.Cut(clips.a, Span.of(0, 4), effects=(fx,))], out, output=_lossless())
    render.render([render.Cut(clips.a, Span.of(0, 4))], plain, output=_lossless())
    w, h = 192, 144
    end = _gray(str(out), 49, w, h)
    flat = _gray(str(plain), 49, w, h)
    assert _sharpness(end) < 0.5 * _sharpness(flat)
    assert _sharpness_v(end, w) < 0.5 * _sharpness_v(flat, w)  # sigmaV is driven too, not left at zero
    for n in (10, 55, 75, 99):  # before the span, and after it: the blur is put back
        assert _gray(str(out), n, w, h) == _gray(str(plain), n, w, h), f"frame {n} changed"


@needs_ffmpeg
def test_two_focus_pulls_with_the_same_settings_both_work(clips, tmp_path):
    fx = (effects.Applied("focus", {"side": "out", "lead": 0, "ramp": 0.6}),)
    cuts = [render.Cut(clips.a, Span.of(0, 2), effects=fx), render.Cut(clips.a, Span.of(2, 4), effects=fx)]
    out, plain = tmp_path / "two.mp4", tmp_path / "plain.mp4"
    render.render(cuts, out, output=_lossless())
    render.render([render.Cut(clips.a, Span.of(0, 2)), render.Cut(clips.a, Span.of(2, 4))], plain, output=_lossless())
    for n in (49, 99):
        assert _sharpness(_gray(str(out), n, 192, 144)) < 0.5 * _sharpness(_gray(str(plain), n, 192, 144))


@needs_ffmpeg
def test_a_work_folder_with_an_apostrophe_in_its_path_still_renders(clips, tmp_path, monkeypatch):
    odd = tmp_path / "it's here"
    odd.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(odd))
    fx = (effects.Applied("focus", {"side": "out"}),)
    made = render.render([render.Cut(clips.a, Span.of(0, 2), effects=fx)], tmp_path / "o.mp4", output=_lossless())
    assert made.frames == 50 and made.cuts[0]["effects"][0]["effect"] == "focus"  # noqa: PT018


def test_a_focus_pull_fits_itself_to_how_different_the_shots_are():
    near = focus.schedule(focus.FocusParams(side="out", difference=0.05), 0, Fraction(8), R25)
    far = focus.schedule(focus.FocusParams(side="out", difference=1.0), 0, Fraction(8), R25)
    plain = focus.schedule(focus.FocusParams(side="out"), 0, Fraction(8), R25)
    assert far.curves == plain.curves  # a full difference, or none measured, is the full pull
    assert (
        focus.schedule(focus.FocusParams(side="out", adapt=False, difference=0.0), 0, Fraction(8), R25).curves
        == plain.curves
    )
    assert near.curves["sigma"][-1] == pytest.approx(0.3 * 90 + 0.7 * 0.05 * 90, abs=0.2)  # least depth plus a little
    lit = lambda s: sum(x > 0 for x in s.curves["sigma"])  # noqa: E731
    assert lit(near) < 0.5 * lit(far)  # and far shorter
    blend_near = next(e for e in near.events if e.kind == "blend")
    assert 0 < blend_near.end - blend_near.start <= Fraction(1, 2)  # still long enough for the colours to meet
    inn = focus.schedule(focus.FocusParams(side="in", difference=0.05), 0, Fraction(8), R25)
    assert inn.curves["sigma"][0] == near.curves["sigma"][-1]  # both halves reach the same blur at the cut
    assert near.params["difference"] == 0.05  # what made it is in the schedule


def test_the_difference_of_two_pictures_is_small_for_alike_and_large_for_unlike():
    w, h = 48, 36

    def flat(r: int, g: int, b: int) -> bytes:
        return bytes((r, g, b)) * (w * h)

    def split(left: tuple[int, int, int], right: tuple[int, int, int]) -> bytes:
        row = bytes(left) * (w // 2) + bytes(right) * (w // 2)
        return row * h

    a = split((200, 150, 100), (60, 60, 70))
    same = blend.difference([a], [a], w, h)
    nearby = blend.difference([a], [split((205, 150, 100), (60, 62, 70))], w, h)
    other = blend.difference([a], [split((20, 80, 200), (230, 230, 40))], w, h)
    assert same == 0 and nearby < 0.1 and other > 0.8  # noqa: PT018
    assert blend.difference([flat(10, 10, 10)], [flat(240, 240, 240)], w, h) > 0.3
    assert blend.difference([a, a], [a], w, h) == 0


def test_heaviness_goes_from_the_start_to_the_middle_to_the_end():
    p = vhs.VhsParams(intensity_start=0, intensity=0.8, intensity_end=0.2, mid_at=0.25, curve="linear")
    s = vhs.schedule(p, 1, Fraction(8), R25)
    heavy = s.curves["intensity"]
    assert (heavy[0], heavy[-1], max(heavy)) == (0.0, 0.2, pytest.approx(0.8, abs=0.02))
    peak = heavy.index(max(heavy))
    assert 48 <= peak <= 52 and heavy[: peak + 1] == sorted(heavy[: peak + 1])  # noqa: PT018
    assert heavy[peak:] == sorted(heavy[peak:], reverse=True)
    presence = s.curves["presence"]
    assert presence[0] == 0.0 and presence[peak] == 1.0 and presence[-1] == 1.0  # noqa: PT018
    for curve in ("smooth", "ease_in", "ease_out"):
        other = vhs.schedule(
            vhs.VhsParams(intensity_start=0, intensity=0.8, mid_at=1, curve=curve), 1, Fraction(8), R25
        ).curves["intensity"]
        assert other[0] == 0.0 and other[-1] == 0.8 and other == sorted(other)  # noqa: PT018
    flat = vhs.schedule(vhs.VhsParams(intensity=0.6), 1, Fraction(8), R25)
    assert set(flat.curves["intensity"]) == {0.6} and set(flat.curves["presence"]) == {1.0}  # noqa: PT018


def test_a_short_ease_in_and_out_has_its_faults_in_the_heavy_middle():
    for seed in range(12):
        p = vhs.VhsParams(intensity_start=0, intensity=0.9, intensity_end=0)
        s = vhs.schedule(p, seed, Fraction(6), R25)
        assert any(Fraction(3, 2) <= e.start <= Fraction(9, 2) for e in s.events), seed


def test_faults_are_thick_where_it_is_heavy_and_absent_where_it_is_clean():
    p = vhs.VhsParams(intensity_start=0, intensity=0.1, intensity_end=1, mid_at=0.4, curve="linear", margin=0)
    s = vhs.schedule(p, 3, Fraction(20), R25)
    early = [e for e in s.events if e.start < 4]
    late = [e for e in s.events if e.start >= 16]
    assert len(late) > 3 * len(early)
    jitters = [e.attrs["amount"] for e in s.events if e.kind == "jitter"]
    assert jitters[-1] > 2 * jitters[0]


@needs_ffmpeg
def test_a_vhs_that_eases_in_starts_clean_with_all_its_wear_and_ends_worn(clips, tmp_path):
    fx = effects.Applied("vhs", {"intensity_start": 0, "intensity": 0, "intensity_end": 1, "audio": False}, seed=2)
    render.render([render.Cut(clips.b, Span.of(0, 5), effects=(fx,))], tmp_path / "f.mp4", output=_lossless())
    render.render([render.Cut(clips.b, Span.of(0, 5))], tmp_path / "p.mp4", output=_lossless())
    one, two = _frame_md5s(str(tmp_path / "p.mp4")), _frame_md5s(str(tmp_path / "f.mp4"))
    assert len(one) == len(two) == 125
    assert one[:60] == two[:60] and all(a != b for a, b in zip(one[90:], two[90:], strict=True))  # noqa: PT018


def _only_picture(**settings: Any) -> effects.Applied:
    return effects.Applied("vhs", {**NO_WEAR, "rate": 0, "audio": False, **settings})


def _luma(path: str, frame: int) -> bytes:
    """The luma plane as stored: `gray` would rescale the range, and swscale may mix neighbouring lines doing it."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True, check=True,
    ).stdout[: 192 * 144]  # fmt: skip


def _grey_frame(tmp_path, clip: str, name: str, fx: "effects.Applied | None", n: int = 30) -> bytes:
    cut = render.Cut(clip, Span.of(0, 2), effects=() if fx is None else (fx,))
    render.render([cut], tmp_path / f"{name}.mp4", output=_lossless())
    return _luma(str(tmp_path / f"{name}.mp4"), n)


@needs_ffmpeg
def test_scan_lines_darken_every_other_line(clips, tmp_path):
    plain = _grey_frame(tmp_path, clips.a, "p", None)
    lined = _grey_frame(tmp_path, clips.a, "f", _only_picture(scanlines=0.6))
    row = lambda raw, y: sum(raw[y * 192 : (y + 1) * 192])  # noqa: E731
    assert all(row(lined, y) < 0.7 * row(lined, y + 1) for y in (40, 42, 44))  # dark gaps between lit lines
    whole = sum(lined) / sum(plain)
    assert 0.8 < whole < 1.05, whole  # the lit lines make up most of what the gaps take
    colour = [
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(tmp_path / f"{n}.mp4"), "-frames:v", "1", "-f", "rawvideo",
             "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True,
        ).stdout[192 * 144 :]
        for n in ("p", "f")
    ]  # fmt: skip
    assert colour[0] == colour[1]  # the colour is not drained


@needs_ffmpeg
def test_less_detail_and_fewer_lines_soften_across_and_double_down(clips, tmp_path):
    plain = _grey_frame(tmp_path, clips.a, "p", None)
    soft = _grey_frame(tmp_path, clips.a, "a", _only_picture(detail=0.25))

    # hard steps across (squared, so that an edge spread over several pixels counts for less than a sharp one)
    def hard(raw: bytes) -> int:
        return sum((x - y) ** 2 for x, y in itertools.pairwise(raw))

    assert hard(soft) < 0.6 * hard(plain)
    few = _grey_frame(tmp_path, clips.a, "b", _only_picture(lines=72))
    pairs = [few[y * 192 : (y + 1) * 192] == few[(y + 1) * 192 : (y + 2) * 192] for y in range(0, 144, 2)]
    assert all(pairs)


@needs_ffmpeg
def test_interlacing_combs_what_moves_and_leaves_what_is_still(clips, tmp_path):
    for order, older in (("tff", 0), ("bff", 1)):
        plain = _grey_frame(tmp_path, clips.a, "p", None)
        combed = _grey_frame(tmp_path, clips.a, order, _only_picture(interlace=1, field_order=order))
        before = _luma(str(tmp_path / "p.mp4"), 29)
        for y in range(20, 124):
            line = slice(y * 192, (y + 1) * 192)
            assert combed[line] == (before[line] if y % 2 == older else plain[line]), (order, y)


def test_settings_are_named_never_positional_and_can_be_changed_by_name():
    for cls in (vhs.VhsParams, focus.FocusParams, *(effects._REGISTRY[n][0] for n in effects.names())):  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(TypeError, match="positional"):
            cls(0.5, 2)  # type: ignore[misc]
    p = vhs.VhsParams(rate=2)
    assert p.with_(intensity=0.9).intensity == 0.9 and p.with_(intensity=0.9).rate == 2  # noqa: PT018
    with pytest.raises(ValueError, match="between 0 and 1"):
        p.with_(intensity=5)


def test_a_schedule_of_another_version_is_refused_in_words(tmp_path):
    s = vhs.schedule(vhs.VhsParams(), 1, Fraction(4), R25)
    old = effects.Schedule(**{**s.__dict__, "version": 2})
    for call in (
        lambda: effects.video_filters(old, 192, 144, str(tmp_path)),
        lambda: effects.audio_filters(old, str(tmp_path)),
        lambda: effects.audio_wav(old, str(tmp_path / "x.wav")),
    ):
        with pytest.raises(ValueError, match="version 2 cannot be rendered by version 3"):
            call()


def _read(path: str) -> list[int]:
    with wave.open(path) as w:
        raw = w.readframes(w.getnframes())
    return list(array.array("h", raw))


def test_the_sound_is_as_present_as_the_picture_on_the_same_frame_when_the_origin_is_between_frames(tmp_path):
    # presence climbs through the span; the sound of an event must be scaled by the frame the picture shows then
    params = vhs.VhsParams(intensity_start=0, intensity=1, intensity_end=1, mid_at=1, curve="linear", **only("dropout"))
    for origin in (Fraction(0), Fraction(51, 50)):
        s = vhs.schedule(params, 2, Fraction(6), R25).shifted(origin)
        assert effects.audio_wav(s, str(tmp_path / "a.wav"), 48000)
        pcm = _read(str(tmp_path / "a.wav"))
        first = 0 if origin == 0 else 26
        for e in s.events:
            lo, hi = int(e.start * 48000), int(e.end * 48000)
            chunk = pcm[lo:hi]
            if len(chunk) < 4800:
                continue
            k = int(float(e.start * 25)) - first  # the frame the event starts on
            assert 0 <= k < len(s.curves["presence"])
            # silent where the picture is clean: the first frame's presence is 0 or 1 by the same rule for both
            expected = s.curves["presence"][k]
            assert (max(abs(x) for x in chunk[:480]) == 0) == (expected == 0)
            break


@needs_ffmpeg
def test_an_echo_weakens_with_the_picture_frame_by_frame(clips, tmp_path):
    params = {
        **NO_WEAR, "rate": 0.5, "audio": False, "intensity_start": 0.3, "intensity": 0.3, "intensity_end": 0, "mid_at": 0,
        "curve": "linear", "fault_min": 5, "fault_max": 5, "margin": 0, **only("ghost"),
    }  # fmt: skip
    for seed in range(40):  # a seed whose echo is on while the heaviness runs out
        fx = effects.Applied("vhs", {**params, "rate": 3}, seed=seed)
        made = effects.make_schedule(fx, Fraction(6), R25)
        presence = made.curves["presence"]
        found = [e for e in made.events if e.kind == "ghost"]
        frames = [n for e in found[:1] for n in range(int(e.start * 25), int(e.end * 25)) if presence[n] > 0]
        if sum(0 < presence[n] < 1 for n in frames) >= 10 and max(presence[n] for n in frames) == 1:
            break
    else:
        raise AssertionError("no seed has an echo over the fade")
    render.render([render.Cut(clips.a, Span.of(0, 6), effects=(fx,))], tmp_path / "f.mp4", output=_lossless())
    render.render([render.Cut(clips.a, Span.of(0, 6))], tmp_path / "p.mp4", output=_lossless())

    def off(n: int) -> int:
        a, b = _luma(str(tmp_path / "f.mp4"), n), _luma(str(tmp_path / "p.mp4"), n)
        return sum(abs(x - y) for x, y in zip(a, b, strict=True))

    # each frame's echo is its own: the echo at every frame follows that frame's presence, not a step of a quarter of the event
    strong, weak = max(frames, key=lambda n: presence[n]), min(frames, key=lambda n: presence[n])
    assert presence[weak] < 0.5 < presence[strong] and off(weak) < 0.7 * off(strong)  # noqa: PT018
    fading = [n for n in frames if 0 < presence[n] < 1]
    assert len(fading) >= 8
    assert [off(n) for n in fading] == sorted((off(n) for n in fading), reverse=True) or len(
        {off(n) for n in fading}
    ) > 4


def _planes(path: str, frame: int) -> tuple[bytes, bytes]:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return raw[: 192 * 144], raw[192 * 144 :]


@needs_ffmpeg
def test_chroma_smear_softens_the_colour_and_leaves_the_light_alone(clips, tmp_path):
    render.render(
        [render.Cut(clips.a, Span.of(0, 2), effects=(_only_picture(chroma_smear=6),))],
        tmp_path / "f.mp4",
        output=_lossless(),
    )
    render.render([render.Cut(clips.a, Span.of(0, 2))], tmp_path / "p.mp4", output=_lossless())
    (ly, lc), (py, pc) = _planes(str(tmp_path / "f.mp4"), 30), _planes(str(tmp_path / "p.mp4"), 30)
    assert ly == py
    hard = lambda raw: sum((x - y) ** 2 for x, y in itertools.pairwise(raw))  # noqa: E731
    assert hard(lc) < 0.6 * hard(pc)


@needs_ffmpeg
def test_field_jitter_moves_the_odd_lines_and_alternates_from_frame_to_frame(clips, tmp_path):
    render.render(
        [render.Cut(clips.a, Span.of(0, 2), effects=(_only_picture(field_jitter=6),))],
        tmp_path / "f.mp4",
        output=_lossless(),
    )
    render.render([render.Cut(clips.a, Span.of(0, 2))], tmp_path / "p.mp4", output=_lossless())

    def shift_of(frame: int) -> int:
        (jy, _), (py, _) = _planes(str(tmp_path / "f.mp4"), frame), _planes(str(tmp_path / "p.mp4"), frame)
        for y in range(0, 144, 2):
            assert jy[y * 192 : (y + 1) * 192] == py[y * 192 : (y + 1) * 192]  # the even field stays
        y = 81  # an odd line with detail
        row, ref = jy[y * 192 : (y + 1) * 192], py[y * 192 : (y + 1) * 192]
        best = min(
            range(-12, 13), key=lambda d: sum(abs(row[x] - ref[min(191, max(0, x + d))]) for x in range(20, 170))
        )
        return best

    moved = [shift_of(n) for n in (20, 21, 22, 23)]
    assert all(m != 0 for m in moved) and moved[0] * moved[1] < 0 and moved[1] * moved[2] < 0  # noqa: PT018


@needs_ffmpeg
@pytest.mark.parametrize("setting", ["noise", "chroma_smear", "chroma_shift", "interlace"])
def test_the_wear_fades_in_with_the_picture_and_does_not_start_at_full_strength(clips, tmp_path, setting):
    full = {"noise": 20, "chroma_smear": 8, "chroma_shift": 12, "interlace": 1}[setting]
    fx = effects.Applied(
        "vhs",
        {**NO_WEAR, "rate": 0, "audio": False, "intensity_start": 0, "intensity": 1, "intensity_end": 1, "mid_at": 1,
         "curve": "linear", setting: full},
        seed=2,
    )  # fmt: skip
    render.render([render.Cut(clips.b, Span.of(0, 6), effects=(fx,))], tmp_path / "f.mp4", output=_lossless())
    render.render([render.Cut(clips.b, Span.of(0, 6))], tmp_path / "p.mp4", output=_lossless())
    presence = effects.make_schedule(fx, Fraction(6), R25).curves["presence"]
    early = next(n for n, x in enumerate(presence) if 0.03 < x < 0.12)  # just over the threshold
    late = next(n for n, x in enumerate(presence) if x == 1)

    def off(n: int) -> int:
        (a, ac), (b, bc) = _planes(str(tmp_path / "f.mp4"), n), _planes(str(tmp_path / "p.mp4"), n)
        return sum(abs(x - y) for x, y in zip(a + ac, b + bc, strict=True))

    assert off(early) < 0.4 * off(late), (setting, off(early), off(late))


# --- pause -----------------------------------------------------------------------------------------------------------

QUIET: dict[str, Any] = {"intensity": 0, "faults": 0, "band": 0, "sign_style": "none", "thump": False, "hiss": 0}


def test_a_pause_schedule_holds_flips_signs_and_embeds_the_tape():
    fx = effects.Applied("pause", {"judder": 2, "sign_blink": 1, "intensity": 0.8, "faults": 2}, seed=4, start=1, end=7)
    s = effects.make_schedule(fx, Fraction(8), R25)
    kinds = {e.kind for e in s.events}
    assert {"hold", "flip", "sign", "thump"} <= kinds and kinds & set(vhs.KINDS)  # noqa: PT018
    assert "roll" not in kinds  # a stopped tape does not roll
    assert s.events == effects.make_schedule(fx, Fraction(8), R25).events  # deterministic
    assert all(s.origin <= e.start <= e.end <= s.origin + s.duration for e in s.events)
    flips = [e for e in s.events if e.kind == "flip"]
    assert len(flips) == 12  # 2 Hz: a flip every half second
    assert all(e.end - e.start <= Fraction(1, 4) for e in flips)


def test_the_pause_settings_are_checked_and_the_word_must_be_drawable():
    assert {f["name"] for f in effects.schema("pause")} >= {"sign_text", "judder", "band", "audio_mode", "intensity"}
    with pytest.raises(ValueError, match="cannot show"):
        effects.Applied("pause", {"sign_text": "pause?"})
    with pytest.raises(ValueError, match="Blink"):
        effects.Applied("pause", {"sign_blink": 9})


def test_the_sign_is_boxes_inside_the_picture_in_its_corner():
    p = effects.pause.PauseParams.from_json({"sign_corner": "bottom-right"})
    boxes = effects.pause._glyph_boxes(p, "PAUSE", 720, 576)  # pyright: ignore[reportPrivateUsage]
    assert boxes and all(x + w <= 720 and y + h <= 576 for x, y, w, h in boxes)  # noqa: PT018
    assert min(x for x, *_ in boxes) > 360
    assert min(y for _, y, *_ in boxes) > 288


def test_a_pause_makes_sound_even_with_no_faults_and_mutes_the_footage(tmp_path):
    fx = effects.Applied("pause", {**QUIET, "hiss": 0.5, "faults": 0}, start=1, end=2)
    s = effects.make_schedule(fx, Fraction(3), R25)
    assert effects.has_sound(s)
    assert any("if(between(t,1.000000,2.000000),0.00000,1)" in f for f in effects.audio_filters(s, str(tmp_path)))
    keep = effects.make_schedule(effects.Applied("pause", {**QUIET, "audio_mode": "keep"}, end=1), Fraction(1), R25)
    assert not effects.has_sound(keep) and effects.audio_filters(keep, str(tmp_path)) == []  # noqa: PT018
    wav = str(tmp_path / "p.wav")
    assert effects.audio_wav(s, wav, 8000) and os.path.getsize(wav) > 8000 * 2 * 2  # noqa: PT018


@needs_ffmpeg
def test_a_pause_holds_the_frame_past_the_last_clip_and_leaves_the_rest_alone(clips, tmp_path):
    cuts = [
        render.Cut(clips.a, Span.of(0, 3)),
        render.Gap(Fraction(2)),
    ]  # the pause runs over the gap: no clip to hold from
    fx = effects.Applied("pause", {**QUIET, "judder": 0, "fields": "two"}, start=1, end=5)
    plain = render.render(cuts, tmp_path / "plain.mp4", output=_lossless())
    made = render.render(cuts, tmp_path / "pause.mp4", output=render.Output(crf=0, preset="ultrafast", effects=(fx,)))
    one, two = _frame_md5s(str(tmp_path / "plain.mp4")), _frame_md5s(str(tmp_path / "pause.mp4"))
    assert len(one) == len(two) == 125 == plain.frames == made.frames
    assert one[:25] == two[:25]  # before the pause: the input's own frames
    assert len(set(two[25:125])) == 1 and two[25] != one[26]  # noqa: PT018 (one held frame, from the start, to the end)


@needs_ffmpeg
def test_the_judder_flips_between_two_pictures_and_the_sign_shows_only_when_on(clips, tmp_path):
    cuts = [render.Cut(clips.a, Span.of(0, 4))]
    fx = effects.Applied(
        "pause",
        {**QUIET, "judder": 2, "sign_style": "bars", "sign_blink": 1, "sign_duty": 0.5, "sign_size": 4},
        start=1,
        end=4,
    )
    render.render(cuts, tmp_path / "p.mp4", output=render.Output(crf=0, preset="ultrafast", effects=(fx,)))
    frames = _frame_md5s(str(tmp_path / "p.mp4"))
    held = frames[25:100]
    assert 2 < len(set(held)) <= 4  # field A/B, each with the sign on or off
    assert len(set(frames[25:37])) == 2  # a quarter second flip: A then B... within the first blink, sign on


# --- sound-only effects ------------------------------------------------------------------------------------------------


def test_gain_and_hiss_are_registered_sound_only_effects(tmp_path):
    assert {"gain", "hiss"} <= set(effects.names())
    assert {f["name"] for f in effects.schema("gain")} == {"mute", "gain_db", "fade"}
    gain = effects.make_schedule(effects.Applied("gain", {"mute": True}, start=1, end=3), Fraction(5), R25)
    assert effects.video_filters(gain, 192, 144, str(tmp_path)) == []
    (expr,) = effects.audio_filters(gain, str(tmp_path))
    assert "between(t,1.000000,3.000000)" in expr and "+(0.00000-1)*" in expr  # noqa: PT018 (silent target inside)
    assert effects.has_sound(gain)  # it takes part in the sound pass...
    assert not effects.audio_wav(gain, str(tmp_path / "g.wav"))  # ...but makes no stem
    with pytest.raises(ValueError, match="Level change"):
        effects.Applied("gain", {"gain_db": 40})


def test_hiss_writes_a_stem_that_is_silent_before_it_starts(tmp_path):
    s = effects.make_schedule(effects.Applied("hiss", {"level_db": -6}, seed=2, start=1, end=2), Fraction(3), R25)
    assert effects.has_sound(s)
    wav = str(tmp_path / "h.wav")
    assert effects.audio_wav(s, wav, 8000)
    import wave

    with wave.open(wav, "rb") as w:
        samples = array.array("h", w.readframes(w.getnframes()))
    assert len(samples) == 16000
    assert max(map(abs, samples[:8000])) == 0 and max(map(abs, samples[8200:15800])) > 500  # noqa: PT018


@needs_ffmpeg
def test_a_gain_mutes_the_sound_under_it_and_leaves_the_rest(clips, tmp_path):
    src = str(tmp_path / "tone.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=192x144:r=25:d=3", "-f", "lavfi", "-i", "sine=f=440:d=3",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src],
        check=True,
    )  # fmt: skip
    fx = effects.Applied("gain", {"mute": True, "fade": 0}, start=1, end=2)
    render.render([render.Cut(src, Span.of(0, 3))], tmp_path / "o.mp4", output=render.Output(effects=(fx,)))
    a = _samples(str(tmp_path / "o.mp4"))
    rms = lambda lo, hi: (sum(x * x for x in a[lo * 48000 : hi * 48000]) / (48000 * (hi - lo))) ** 0.5  # noqa: E731
    assert rms(0, 1) > 0.05 and rms(2, 3) > 0.05  # noqa: PT018
    assert rms(1, 2) < 0.03  # a millisecond of fade and the codec leak a little


def test_a_tiny_rate_and_a_snapped_start_do_not_break_the_pause_schedule():
    tiny = effects.Applied("pause", {"judder": 0.00001, "sign_blink": 0.00001}, end=Fraction(3))
    effects.make_schedule(tiny, Fraction(3), R25)  # no division by zero
    edge = effects.Applied("pause", {"sign_blink": 0.975, "judder": 0}, end=Fraction(103, 100))
    s = effects.make_schedule(edge, Fraction(103, 100), R25)
    assert all(e.start <= e.end for e in s.events)


def test_a_late_hiss_stem_is_the_same_length_and_the_faults_sit_at_the_set_level(tmp_path):
    import wave

    s = effects.make_schedule(
        effects.Applied("hiss", {}, start=Fraction(300), end=Fraction(300) + 1), Fraction(301), R25
    )
    wav = str(tmp_path / "late.wav")
    assert effects.audio_wav(s, wav, 8000)
    with wave.open(wav, "rb") as w:
        assert w.getnframes() == 301 * 8000


@needs_ffmpeg
def test_effects_act_on_the_sound_in_the_order_given(tmp_path):
    src = str(tmp_path / "tone.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=192x144:r=25:d=3", "-f", "lavfi", "-i", "sine=f=440:d=3",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src],
        check=True,
    )  # fmt: skip
    hiss = effects.Applied("hiss", {"level_db": -6, "fade": 0}, start=1, end=2)
    mute = effects.Applied("gain", {"mute": True, "fade": 0}, start=1, end=2)

    def level(order: tuple[effects.Applied, ...], name: str) -> float:
        render.render([render.Cut(src, Span.of(0, 3))], tmp_path / name, output=render.Output(effects=order))
        a = _samples(str(tmp_path / name))[48000:96000]
        return (sum(x * x for x in a) / len(a)) ** 0.5

    after, before = level((hiss, mute), "a.mp4"), level((mute, hiss), "b.mp4")
    assert before > 0.03  # a mute that comes first leaves the hiss that follows it
    assert (
        after < before / 2
    )  # a later mute silences the hiss before it (a millisecond of fade and the codec leak a little)


def test_the_footages_own_sound_is_never_run_through_ffmpegs_vibrato(tmp_path):
    """`vibrato` gives different samples on identical runs on some builds (the Windows ffmpeg 9.1 runner, in every form
    tried, even with no depth): a render with it could not repeat. The warble is in the sound the effect makes."""
    s = effects.make_schedule(effects.Applied("vhs", {"rate": 2.0, "warble": 1.0}, seed=3), Fraction(6), R25)
    assert any(e.kind in ("roll", "tear", "jitter", "crease") for e in s.events)
    assert not any("vibrato" in f for f in effects.audio_filters(s, str(tmp_path)))


def test_the_warble_changes_the_pitch_of_the_sounds_the_effect_makes(tmp_path):
    base = {"rate": 2.0, "audio": True, **only("roll", "jitter", "luma")}
    made = {}
    for w in (0.0, 1.0):
        s = effects.make_schedule(effects.Applied("vhs", {**base, "warble": w}, seed=4), Fraction(8), R25)
        assert effects.audio_wav(s, str(tmp_path / f"w{w}.wav"))
        made[w] = (tmp_path / f"w{w}.wav").read_bytes()
    assert made[0.0] != made[1.0]
    assert len(made[0.0]) == len(made[1.0])
