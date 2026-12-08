"""effects: the pure parts (settings, schedules, cue sheets) and, against the real ffmpeg, what a render does with them.

The renders check what an app relies on, each against pixels and samples rather than by eye: frames outside every event
are bit-identical to the same render without the effect; every event frame differs; the same schedule gives the same
bytes; the sound's onsets sit within a frame of the events in the *rendered file*; at a focus pull's cut both sides are
blurred and the picture sharpens again afterwards.

CI installs ffmpeg and sets STRATA_TEST_FFMPEG=1, so a missing tool fails there; elsewhere the ffmpeg tests skip and say why."""

import array
import itertools
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pytest

from strata_python import effects, mediatime, render
from strata_python.effects import focus, vhs
from strata_python.mediatime import Span

HAVE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(
    not HAVE and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)
R25 = mediatime.Rate.parse(25)
NO_WEAR: dict[str, Any] = {"chroma_shift": 0, "softness": 0, "noise": 0, "headswitch": 0}


# --- settings --------------------------------------------------------------------------------------------------------


def test_settings_are_checked_and_say_which_one_is_wrong():
    assert vhs.VhsParams.from_json({}) == vhs.VhsParams()
    assert vhs.VhsParams.from_json({"rate": 2}).rate == 2
    for bad, match in (
        ({"rate": 99}, r"Events a second \(rate\) must be between 0 and 10"),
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
    assert effects.names() == ["focus", "vhs"]
    with pytest.raises(ValueError, match="no effect called 'blur'"):
        effects.schema("blur")


def test_an_applied_effect_is_checked_and_round_trips():
    a = effects.Applied("vhs", {"rate": 2}, seed=4, start=1, end=Fraction(7, 2))
    assert a.params["rate"] == 2 and a.params["roll_bar"] == 14.0  # every setting named, defaults filled in  # noqa: PT018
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
    previous_end = Fraction(0)
    for e in one.events:
        assert e.start * 25 == int(e.start * 25) and e.end * 25 == int(e.end * 25)  # on frames  # noqa: PT018
        assert e.end > e.start and e.start >= Fraction(1, 2) and e.end <= Fraction(8) - Fraction(1, 2)  # noqa: PT018
        assert e.start >= previous_end  # in order, not overlapping
        previous_end = e.end


def test_settings_decide_what_happens():
    base = {"rate": 3.0, "margin": 0.2}
    none = vhs.schedule(vhs.VhsParams(rate=0), 1, Fraction(8), R25)
    assert none.events == ()
    only_tears = vhs.schedule(
        vhs.VhsParams(**base, roll_weight=0, static_weight=0, dropout_weight=0), 1, Fraction(8), R25
    )
    assert only_tears.events and {e.kind for e in only_tears.events} == {"tear"}  # noqa: PT018
    mono = vhs.schedule(
        vhs.VhsParams(**base, roll_weight=0, tear_weight=0, dropout_weight=0, static_mono=True), 1, Fraction(8), R25
    )
    assert all(e.attrs["mono"] for e in mono.events)
    left = vhs.schedule(
        vhs.VhsParams(**base, tear_weight=0, static_weight=0, dropout_weight=0, roll_direction="up"),
        1,
        Fraction(8),
        R25,
    )
    assert {e.attrs["direction"] for e in left.events} == {-1}
    assert not vhs.schedule(vhs.VhsParams(rate=3.0, margin=5.0), 1, Fraction(8), R25).events or all(
        e.start >= 5 for e in vhs.schedule(vhs.VhsParams(rate=3.0, margin=5.0), 1, Fraction(8), R25).events
    )


def test_the_cue_sheet_is_the_events_in_time_order_as_json():
    s = vhs.schedule(vhs.VhsParams(rate=2.0), 3, Fraction(6), R25).shifted(Fraction(10))
    cues = s.cues()
    assert cues and [c["t"] for c in cues] == sorted((c["t"] for c in cues), key=mediatime.rational)  # noqa: PT018
    assert all(mediatime.rational(c["t"]) >= 10 for c in cues)  # shifted into the edit's time
    assert {"t", "end", "kind", "intensity"} <= set(cues[0])
    assert effects.Schedule.from_json(s.to_json()) == s  # what an app stores, and reads back


def test_a_focus_out_ramps_up_to_the_cut_and_in_breathes_down_from_it():
    out = focus.schedule(focus.FocusParams(side="out", ramp=0.6, peak_sigma=20), 0, Fraction(3), R25)
    sig = out.curves["sigma"]
    assert len(sig) == 75 and sig[:44] == [0.0] * 44  # sharp until the ramp starts, 0.6 s (15 frames) before the end  # noqa: PT018
    assert sig[44:] == sorted(sig[44:]) and sig[-1] > 15  # rising to the cut  # noqa: PT018
    assert [e.kind for e in out.events] == ["defocus", "cut"] and out.events[-1].start == 3  # noqa: PT018
    inn = focus.schedule(focus.FocusParams(side="in", peak_sigma=20, hunt=0.5), 0, Fraction(3), R25)
    sig = inn.curves["sigma"]
    assert sig[0] == 20 and sig[-1] == 0.0  # starts at the cut's blur, sharp at the end  # noqa: PT018
    assert min(sig[3:12]) < sig[0] / 3 and max(sig[8:20]) > min(sig[3:8])  # it swings: down through near-focus, back up  # noqa: PT018
    kinds = [e.kind for e in inn.events]
    assert kinds == ["cut", "breath", "refocus"]
    refocus = inn.events[-1].start
    assert all(s == 0 for s in sig[int(refocus * 25) :])  # sharp from the refocus on, however it swung before
    plain = focus.schedule(focus.FocusParams(side="in", hunt=0), 0, Fraction(3), R25).curves["sigma"]
    assert plain == sorted(plain, reverse=True)  # no breath: a plain refocus
    short = focus.schedule(focus.FocusParams(side="in", tau=5), 0, Fraction(1), R25)
    assert short.events[-1].kind == "breath" and short.events[-1].end == 1  # span ends before the breath does  # noqa: PT018


def test_a_focus_span_that_is_shorter_than_its_ramp_still_ramps():
    s = focus.schedule(focus.FocusParams(side="out", ramp=2.0), 0, Fraction(1), R25)
    assert s.curves["sigma"][0] == 0.0 and s.curves["sigma"][-1] > 0 and s.curves["sigma"][-1] <= 22  # noqa: PT018


def test_filters_are_plain_strings_and_leave_a_quiet_span_alone(tmp_path):
    s = effects.make_schedule(effects.Applied("vhs", {"rate": 0}), Fraction(4), R25)
    assert effects.video_filters(s, 720, 576, str(tmp_path)) != []  # the constant wear is still there
    bare = effects.make_schedule(effects.Applied("vhs", {"rate": 0, **NO_WEAR}), Fraction(4), R25)
    assert effects.video_filters(bare, 720, 576, str(tmp_path)) == []
    assert effects.audio_wav(bare, str(tmp_path / "x.wav")) is False and not (tmp_path / "x.wav").exists()  # noqa: PT018
    assert not effects.has_sound(bare)
    f = effects.make_schedule(effects.Applied("focus"), Fraction(2), R25)
    chain = effects.video_filters(f, 720, 576, str(tmp_path))
    assert chain[0].startswith("sendcmd=f='") and chain[1].startswith("gblur@fx")  # noqa: PT018
    cmds = (tmp_path / next(n for n in os.listdir(tmp_path) if n.endswith(".cmd"))).read_text()
    assert re.match(r"^\d+\.\d+ gblur@fx\w+ sigma \d", cmds)
    assert effects.audio_filters(f, str(tmp_path))[1].startswith("lowpass@fx")
    # Two uses of the same effect get names of their own, or `sendcmd` would hand both's commands to the first filter.
    again = effects.video_filters(f, 720, 576, str(tmp_path))
    assert again[1] != chain[1] and again[0] != chain[0]  # noqa: PT018


def test_integer_settings_take_whole_floats_and_every_number_is_finite():
    assert vhs.VhsParams.from_json({"dropout_lines": 6.0}).dropout_lines == 6
    assert isinstance(effects.Applied("vhs", {"dropout_lines": 6.0}).params["dropout_lines"], int)
    s = vhs.schedule(
        vhs.VhsParams(dropout_lines=6.0, rate=3, roll_weight=0, tear_weight=0, static_weight=0), 1, Fraction(8), R25
    )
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
def test_frames_outside_events_are_untouched_and_every_event_frame_changes(clips, tmp_path):
    params = {"rate": 1.5, "margin": 0.3, "audio": False, **NO_WEAR}
    fx = effects.Applied("vhs", params, seed=3)
    cut = Span.of(0, 6)
    plain = render.render([render.Cut(clips.a, cut)], tmp_path / "plain.mp4", output=_lossless())
    made = render.render([render.Cut(clips.a, cut, effects=(fx,))], tmp_path / "fx.mp4", output=_lossless())
    sched = effects.Schedule.from_json(made.cuts[0]["effects"][0])
    assert {e.kind for e in sched.events} >= {"tear"} and len(sched.events) >= 4  # a schedule worth checking  # noqa: PT018
    one, two = _frame_md5s(str(tmp_path / "plain.mp4")), _frame_md5s(str(tmp_path / "fx.mp4"))
    assert len(one) == len(two) == 150 == plain.frames
    inside: set[int] = set()
    for e in sched.events:
        first, last = int(e.start * 25), int(e.end * 25)
        inside |= set(range(first, last))
        # A roll's first frame has no offset yet; its blanking bar is the only difference there, so allow it to be small
        # but every other frame of every event must differ.
        for n in range(first + (1 if e.kind == "roll" else 0), last):
            assert one[n] != two[n], f"{e.kind} frame {n} did not change"
    outside = [n for n in range(150) if n not in inside]
    assert outside and all(one[n] == two[n] for n in outside), "a frame outside the events changed"  # noqa: PT018


@needs_ffmpeg
def test_the_same_effects_give_the_same_bytes_and_the_manifest_says_what_they_did(clips, tmp_path):
    fx = (effects.Applied("vhs", {"rate": 1.0}, seed=9, start=1, end=5),)
    out = render.Output(preset="ultrafast", effects=(effects.Applied("focus", {"side": "out"}, start=4, end=6),))
    cuts = [render.Cut(clips.a, Span.of(0, 6), effects=fx)]
    one = render.render(cuts, tmp_path / "one.mp4", output=out)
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
        {"rate": 1.2, "margin": 0.4, "roll_weight": 0, "dropout_weight": 0, "audio_gain_db": -6, **NO_WEAR},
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
            clips.a, Span.of(0, 3), effects=(effects.Applied("focus", {"side": "out", "ramp": 0.8, "zoom": 0.03}),)
        ),
        render.Cut(clips.b, Span.of(0, 3), effects=(effects.Applied("focus", {"side": "in"}),)),
    ]
    out = tmp_path / "pull.mp4"
    render.render(cuts, out, output=_lossless())
    plain = tmp_path / "plain.mp4"
    render.render([render.Cut(clips.a, Span.of(0, 3)), render.Cut(clips.b, Span.of(0, 3))], plain, output=_lossless())
    w, h = 192, 144
    last_a, first_b = 74, 75
    for n in (last_a, first_b):
        assert _sharpness(_gray(str(out), n, w, h)) < 0.5 * _sharpness(_gray(str(plain), n, w, h)), (
            f"frame {n} is not blurred"
        )
    assert _sharpness(_gray(str(out), 20, w, h)) == _sharpness(_gray(str(plain), 20, w, h))  # before the ramp
    assert _gray(str(out), 20, w, h) == _gray(str(plain), 20, w, h)  # exactly the same picture
    late = 75 + 70
    assert _gray(str(out), late, w, h) == _gray(str(plain), late, w, h)  # and after the refocus
    ramp = [_sharpness(_gray(str(out), n, w, h)) for n in (50, 62, 70, 74)]
    assert ramp == sorted(ramp, reverse=True)  # blurring as the cut nears


@needs_ffmpeg
def test_a_focus_pull_softens_the_sound_and_opens_it_again(clips, tmp_path):
    src = str(tmp_path / "n.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=25:duration=4", "-f", "lavfi",
                    "-i", "anoisesrc=d=4:r=48000:a=0.3:c=white", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-t", "4", src], check=True)  # fmt: skip
    fx = effects.Applied("focus", {"side": "out", "ramp": 1.0, "lowpass_hz": 300})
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
    fx = effects.Applied("focus", {"side": "out", "ramp": 0.6, "zoom": 0}, start=1, end=2)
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
    fx = (effects.Applied("focus", {"side": "out", "ramp": 0.6}),)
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
