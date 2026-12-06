"""strata_python.mix: ordering and planning on synthetic analyses (plain arithmetic), and the render against the real ffmpeg on
generated tones, checking what a listener would: the mix is as long as the plan says and has no silence in it."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from strata_python import media
from strata_python.mix import (
    Analysis,
    MixError,
    MixOptions,
    camelot,
    camelot_distance,
    filter_graph,
    order_tracks,
    plan_mix,
    render,
    transition_cost,
)

HAVE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def track(
    bpm: float, *, key: str | None = "8A", energy: float = 0.5, seconds: float = 60.0, lufs: float = -14.0
) -> Analysis:
    bar = 4 * 60 / bpm
    first = 0.5
    downbeats = tuple(first + k * bar for k in range(int((seconds - 1 - first) / bar)))
    return Analysis(seconds, bpm, downbeats, lufs, 0.3, seconds - 0.5, energy, key)


def test_camelot_codes_and_distances():
    assert camelot("A", "minor") == "8A"
    assert camelot("C", "major") == "8B"
    assert camelot("Bb", "major") == "6B"
    assert camelot("E", "minor") == "9A"
    with pytest.raises(MixError, match="not a key"):
        camelot("H", "major")
    assert camelot_distance("8A", "8A") == 0
    assert camelot_distance("8A", "9A") == 1
    assert camelot_distance("8A", "8B") == 1  # relative major
    assert camelot_distance("12A", "1A") == 1  # round the wheel
    assert camelot_distance("8A", None) == 3
    assert camelot_distance("8A", "2B") == 7


def test_cost_folds_half_and_double_time():
    a = track(70)
    assert transition_cost(a, track(140)) == pytest.approx(0.0)  # the same groove
    assert transition_cost(a, track(90)) > transition_cost(a, track(72))


def test_order_groups_like_with_like_and_starts_calm():
    ts = [
        track(150, key="3B", energy=0.9),
        track(120, key="8A", energy=0.2),
        track(148, key="3A", energy=0.8),
        track(122, key="8B", energy=0.4),
    ]
    order = order_tracks(ts)
    assert sorted(order) == [0, 1, 2, 3]
    assert order[0] == 1  # the calmest opens
    assert order.index(3) == 1
    assert {order[2], order[3]} == {0, 2}  # 120s then 150s, not back and forth
    assert order_tracks(ts, first=2)[0] == 2
    assert order_tracks([]) == []
    with pytest.raises(MixError, match="no track 9"):
        order_tracks(ts, first=9)


def test_from_json_refuses_what_a_mix_cannot_use():
    ok = {"duration": 10, "bpm": 120, "lufs": -10, "downbeats": [0.5, 2.5], "future": 1}
    assert Analysis.from_json(ok).downbeats == (0.5, 2.5)
    assert Analysis.from_json(Analysis.from_json(ok).to_json()) == Analysis.from_json(ok)
    with pytest.raises(MixError, match="lacks"):
        Analysis.from_json({"duration": 10})
    with pytest.raises(MixError, match="no tempo"):
        Analysis.from_json({**ok, "bpm": 0})
    with pytest.raises(MixError, match="no steady beat"):
        Analysis.from_json({**ok, "bpm": None})


def test_close_tempos_are_beatmatched_on_bar_lines():
    ts = [track(120), track(124), track(126)]
    plan = plan_mix(ts)
    assert [h.beatmatched for h in plan.handovers] == [True, True]
    assert len({round(t, 3) for t in plan.tempo.values()}) == 1  # one playing tempo for the run
    for s in plan.segments:
        assert abs(s.speed - 1) <= 0.06 + 1e-9
    for k, h in enumerate(plan.handovers):
        a, b = plan.segments[k], plan.segments[k + 1]
        assert b.at == pytest.approx(h.at)  # the next track begins when the overlap does
        assert a.at + a.length == pytest.approx(h.at + h.seconds)  # and the last one ends with it
        assert a.fade_out == b.fade_in == h.seconds
        assert any(abs(b.start - d) < 1e-9 for d in ts[b.track].downbeats)  # entering on a bar line
        assert any(abs(a.end - h.seconds * a.speed - d) < 1e-6 for d in ts[a.track].downbeats)  # leaving on one
    assert plan.duration == pytest.approx(plan.segments[-1].at + plan.segments[-1].length)
    assert plan.segments[1].bass_swap_in
    assert plan.segments[0].bass_swap_out


def test_far_tempos_crossfade_plainly_at_native_speed():
    plan = plan_mix([track(90), track(128)])
    h = plan.handovers[0]
    assert not h.beatmatched
    assert h.seconds == 8.0
    assert [s.speed for s in plan.segments] == [1.0, 1.0]
    assert not plan.segments[1].bass_swap_in


def test_short_tracks_shrink_the_overlap_or_fall_back():
    plan = plan_mix([track(120, seconds=20), track(120, seconds=20)])
    h = plan.handovers[0]
    assert h.beatmatched
    assert h.seconds < 8 * 2.0
    assert plan_mix([track(120, seconds=3), track(120, seconds=3)]).handovers[0].beatmatched is False
    assert len(plan_mix([track(100)]).segments) == 1
    with pytest.raises(MixError, match="no tracks"):
        plan_mix([])


def test_loudness_is_levelled_within_limits():
    plan = plan_mix([track(100, lufs=-20), track(100, lufs=-3), track(100, lufs=-60)], MixOptions(max_gain_db=12))
    assert [round(s.gain_db) for s in plan.segments] == [6, -11, 12]


def test_filter_graph_names_every_segment_and_one_output():
    g = filter_graph(plan_mix([track(120), track(122)]))
    assert g.count("atrim") == 2
    assert g.endswith("[mix]")
    assert "lowpass" in g
    assert "alimiter" in g
    assert "lowpass" not in filter_graph(plan_mix([track(120), track(122)], MixOptions(bass_swap=False)))


needs_ffmpeg = pytest.mark.skipif(
    not HAVE, reason="ffmpeg is not installed (CI installs it and sets STRATA_TEST_FFMPEG=1)"
)


def tone(path: Path, hz: int, seconds: float) -> Path:
    media.ffmpeg(["-f", "lavfi", "-i", f"sine=f={hz}:d={seconds}:r=44100", "-ac", "2", path])
    return path


def silences(path: Path) -> list[str]:
    p = subprocess.run(
        [media.tool("ffmpeg"), "-nostdin", "-i", str(path), "-af", "silencedetect=n=-50dB:d=0.2", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return re.findall(r"silence_start: [\d.]+", p.stderr)


@needs_ffmpeg
@pytest.mark.parametrize("bass_swap", [True, False])
def test_render_is_as_long_as_planned_and_never_silent(tmp_path: Path, bass_swap: bool):
    ts = [track(120, seconds=40), track(124, seconds=40), track(90, seconds=40)]
    files = [tone(tmp_path / f"t{i}.wav", hz, 40) for i, hz in enumerate((220, 330, 440))]
    o = MixOptions(bars=2, bass_swap=bass_swap, plain_fade_s=3)
    plan = plan_mix(ts, o)
    out = tmp_path / "mix.flac"
    seen: list[float] = []
    render(plan, files, out, options=o, progress=seen.append)
    assert media.duration(out) == pytest.approx(plan.duration, abs=0.3)
    assert silences(out) == []
    assert seen
    assert max(seen) > plan.duration / 2
    with pytest.raises(MixError, match="no file"):
        render(plan, files[:1], tmp_path / "x.flac", options=o)


def test_a_very_short_track_never_places_a_segment_before_the_mix_starts():
    plan = plan_mix([track(90, seconds=60), track(90, seconds=1.2), track(90, seconds=60)])
    assert all(s.at >= 0 for s in plan.segments)
    assert all(s.fade_out <= s.length for s in plan.segments)


def test_the_overlap_never_outruns_the_track_that_comes_in():
    plan = plan_mix([track(120, seconds=60), track(120, seconds=6)])
    first = plan.handovers[0]
    if first.beatmatched:
        assert first.seconds <= (6 - 0.3) + 1e-6  # only what the short track has left from its entry bar
    assert plan.segments[-1].fade_in <= plan.segments[-1].length + 1e-6


def test_bar_grids_that_drift_apart_crossfade_instead_of_claiming_a_match():
    steady = track(120, seconds=90)
    drifting = Analysis(
        90, 120, tuple(0.5 + k * 2.1 for k in range(40)), -14.0, 0.3, 89.5, 0.5, "8A"
    )  # 120 BPM said, 2.1 s bars heard
    plan = plan_mix([steady, drifting])
    assert [h.beatmatched for h in plan.handovers] == [False]


def test_the_bass_follows_the_plain_fades_either_side_of_a_swap():
    lows = [
        p for p in filter_graph(plan_mix([track(90), track(120), track(120), track(90)])).split(";") if "lowpass" in p
    ]
    assert "afade=t=in:st=0.0000:d=8.0000" in lows[0]  # entered by a plain crossfade: the bass fades in with the rest
    assert "afade=t=out:st=51.0000:d=8.0000" in lows[1]  # leaves by a plain crossfade: the bass fades out with the rest
