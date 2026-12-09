"""render against the real ffmpeg on tiny generated files whose frames say their own number (the picture's brightness is
16 + 2 x frame), so a test reads back exactly which source frames each cut kept.

CI installs ffmpeg and sets STRATA_TEST_FFMPEG=1, so a missing tool fails there; elsewhere these skip and say why."""

import json
import os
import shutil
import struct
import subprocess
from fractions import Fraction

import pytest

from strata_python import media, mediatime, render
from strata_python.mediatime import Span

HAVE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
pytestmark = pytest.mark.skipif(
    not HAVE and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)


def _make(out, *args):
    if not HAVE:
        pytest.fail("ffmpeg and ffprobe must be installed for this test")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return str(out)


# 100 frames at 25 fps, each a flat grey of 16 + 2 x its number, a keyframe every 25 frames (so a seek lands between).
_NUMBERED = "geq=lum='16+2*N':cb=128:cr=128"


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("render")
    return {
        "a": _make(
            d / "a.mp4",
            "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=25:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4",
            "-vf", _NUMBERED, "-c:v", "libx264", "-qp", "0", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ),
        "silent": _make(  # no audio, interlaced as a tape is, and a size that is not the output's
            d / "silent.mkv",
            "-f", "lavfi", "-i", "color=c=black:size=720x576:rate=25:duration=2",
            "-vf", _NUMBERED + ",setfield=tff", "-c:v", "libx264", "-qp", "0", "-g", "25", "-pix_fmt", "yuv420p",
        ),
    }  # fmt: skip


def _frame_numbers(path: str) -> list[int]:
    """The source frame number of every frame of `path`, from its mean brightness (ffmpeg's signalstats)."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
         "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout  # fmt: skip
    return [round((float(line.split("=")[1]) - 16) / 2) for line in out.splitlines() if "YAVG" in line]


def _pcm(path: str) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-"],
        check=True,
        capture_output=True,
    ).stdout


def _samples(path: str) -> int:
    return len(_pcm(path)) // 2


def test_each_cut_keeps_exactly_its_frames_in_order(sources, tmp_path):
    cuts = [
        render.Cut(sources["a"], Span.of("13/25", "1"), interlace="progressive"),  # frames 13..24, across no keyframe
        render.Cut(sources["a"], Span.of("3", "86/25"), interlace="progressive"),  # 75..85, starting on a keyframe
        render.Cut(sources["a"], Span.of("0", "2/25"), interlace="progressive"),  # 0..1, back to the start
        render.Cut(sources["a"], Span.of("1.01", "1.1"), interlace="progressive"),  # off-frame: frames starting inside
    ]
    made = render.render(cuts, tmp_path / "reel.mp4", output=render.Output(crf=0, preset="ultrafast"))
    expected = [*range(13, 25), *range(75, 86), 0, 1, 26, 27]
    assert _frame_numbers(str(tmp_path / "reel.mp4")) == expected
    assert made.frames == len(expected)
    assert made.duration == Fraction(len(expected), 25)
    assert [c["frames"] for c in made.cuts] == [[13, 25], [75, 86], [0, 2], [26, 28]]
    assert [c["at"] for c in made.cuts] == ["0", "12/25", "23/25", "1"]


def test_sound_is_exactly_as_long_as_the_picture_with_silence_for_a_file_without_it(sources, tmp_path):
    cuts = [
        render.Cut(sources["a"], Span.of("0.4", "1.24")),
        render.Cut(sources["silent"], Span.of("0", "0.48")),
        render.Cut(sources["a"], Span.of("3.6", "4"), gain_db=-6),
    ]
    made = render.render(cuts, tmp_path / "reel.mp4", output=render.Output(preset="ultrafast"))
    assert made.duration == Fraction(21 + 12 + 10, 25)
    # AAC adds priming samples at the start; decoded, the file is the edit's length to within one AAC frame.
    assert abs(_samples(str(tmp_path / "reel.mp4")) - made.duration * 48000) <= 1024
    # The first file's shape (320x240) is the output's; the 720x576 file (5:4, square pixels) is fitted inside it.
    assert made.probe.video is not None
    assert (made.probe.video.width, made.probe.video.height) == (320, 240)
    assert made.cuts[1]["interlace"] == "tff"


def test_the_same_edit_renders_the_same_bytes_and_says_how(sources, tmp_path):
    cuts = [render.Cut(sources["a"], Span.of("1", "2")), render.Cut(sources["a"], Span.of("0", "0.5"))]
    one = render.render(cuts, tmp_path / "one.mp4", output=render.Output(preset="ultrafast"))
    two = render.render(cuts, tmp_path / "two.mp4", output=render.Output(preset="ultrafast"))
    assert one.sha256 == two.sha256
    manifest = one.manifest()
    json.dumps(manifest)
    assert manifest["recipe"] == render.RECIPE
    assert manifest["file"]["sha256"] == one.sha256
    assert manifest["file"]["frames"] == 38
    assert manifest["output"]["crf"] == 18
    assert "x264 core" in manifest["ffmpeg"]
    assert str(tmp_path / "one.mp4") in manifest["command"]
    assert one.ffmpeg.startswith(render.ffmpeg_version())


def test_output_height_is_never_above_the_source_and_the_rate_can_be_changed(sources, tmp_path):
    made = render.render(
        [render.Cut(sources["silent"], Span.of("0", "1"))],
        tmp_path / "small.mp4",
        output=render.Output(height=1080, rate=mediatime.Rate.parse("50"), preset="ultrafast"),
    )
    assert made.height == 576
    assert made.frames == 50
    assert made.probe.video is not None
    assert made.probe.video.height == 576


def test_a_gap_is_black_and_silent_for_its_length_between_two_cuts(sources, tmp_path):
    cuts = [
        render.Cut(sources["a"], Span.of("0", "10/25"), interlace="progressive"),
        render.Gap(Fraction(5, 25)),
        render.Cut(sources["a"], Span.of("1", "35/25"), interlace="progressive"),
    ]
    made = render.render(cuts, tmp_path / "reel.mp4", output=render.Output(crf=0, preset="ultrafast"))
    assert made.frames == 25
    assert made.duration == Fraction(1)
    assert made.cuts[1] == {"gap": True, "length": "1/5", "at": "2/5"}
    assert made.cuts[2]["at"] == "3/5"
    # The picture's brightness is 16 + 2 x the frame's own number: frames 10..14 are the black gap (16 is black in TV range).
    assert _frame_numbers(str(tmp_path / "reel.mp4")) == [*range(10), *([0] * 5), *range(25, 35)]
    assert abs(_samples(str(tmp_path / "reel.mp4")) - 48000) <= 1024
    # The gap is 0.4 s to 0.6 s; its middle is silent (the edges are left out for the AAC encoder's ringing).
    pcm = _pcm(str(tmp_path / "reel.mp4"))
    middle = struct.unpack(
        f"<{(int(0.55 * 48000) - int(0.45 * 48000))}h", pcm[2 * int(0.45 * 48000) : 2 * int(0.55 * 48000)]
    )
    assert max(abs(v) for v in middle) < 200
    # ...and the cut either side of it is not: the check could not tell a tone from silence otherwise.
    before = struct.unpack("<4800h", pcm[2 * 4800 : 2 * 9600])
    assert max(abs(v) for v in before) > 1000


def test_a_focus_pull_either_side_of_a_gap_is_two_pulls_not_one_blend(sources, tmp_path):
    out = render.Applied("focus", {"side": "out"})
    into = render.Applied("focus", {"side": "in"})
    cuts = [
        render.Cut(sources["a"], Span.of("0", "1"), interlace="progressive", effects=(out,)),
        render.Gap(Fraction(2, 5)),
        render.Cut(sources["a"], Span.of("1", "2"), interlace="progressive", effects=(into,)),
    ]
    made = render.render(cuts, tmp_path / "reel.mp4", output=render.Output(preset="ultrafast"))
    assert made.duration == Fraction(12, 5)
    assert [bool(c.get("gap")) for c in made.cuts] == [False, True, False]


def test_encoder_auto_falls_back_to_x264_where_there_is_no_hardware_and_says_what_it_used(sources, tmp_path):
    cuts = [render.Cut(sources["a"], Span.of("0", "1"), interlace="progressive")]
    soft = render.render(cuts, tmp_path / "soft.mp4", output=render.Output(preset="ultrafast"))
    assert "encoder" not in soft.output  # a software output's JSON is what it was
    auto = render.render(cuts, tmp_path / "auto.mp4", output=render.Output(preset="ultrafast", encoder="auto"))
    assert auto.output["encoder"] == "auto"
    assert auto.output["encoder_used"] in ("libx264", "h264_nvenc", "h264_videotoolbox")
    assert auto.frames == soft.frames == 25
    with pytest.raises(ValueError, match="'software' or 'auto'"):
        render.render(cuts, tmp_path / "x.mp4", output=render.Output(encoder="gpu"))


def test_a_gap_cannot_start_an_edit_or_be_empty(sources, tmp_path):
    with pytest.raises(ValueError, match="begin with a cut"):
        render.render([render.Gap(Fraction(1)), render.Cut(sources["a"], Span.of("0", "1"))], tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="longer than nothing"):
        render.Gap(Fraction(0))
    # half a frame rounds up, never to even: 12.5 frames is 13
    made = render.render(
        [render.Cut(sources["a"], Span.of("0", "1"), interlace="progressive"), render.Gap(Fraction(1, 2))],
        tmp_path / "half.mp4",
        output=render.Output(preset="ultrafast"),
    )
    assert made.duration == Fraction(38, 25)
    with pytest.raises(ValueError, match="shorter than a frame"):
        render.render([render.Cut(sources["a"], Span.of("0", "1")), render.Gap(Fraction(1, 100))], tmp_path / "x.mp4")


def test_an_empty_edit_or_a_cut_with_no_frame_is_refused(sources, tmp_path):
    with pytest.raises(ValueError, match="no cuts"):
        render.render([], tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="keeps no frame"):
        render.render([render.Cut(sources["a"], Span.of("1.01", "1.02"))], tmp_path / "x.mp4")
    assert not (tmp_path / "x.mp4").exists()


def test_a_failed_render_leaves_nothing(sources, tmp_path):
    with pytest.raises(media.MediaError):
        render.render(
            [render.Cut(sources["a"], Span.of("0", "1"))], tmp_path / "x.mp4", output=render.Output(preset="no-such")
        )
    assert not (tmp_path / "x.mp4").exists()


def test_sound_starts_with_the_cut_s_first_frame_not_at_the_seek(sources, tmp_path):
    # Silence, then a tone from exactly 1 s (frame 25). The cut starts on that frame, so its sound starts at once: the
    # half frame the input is sought early (0.98 s) is trimmed from the sound as it is from the picture.
    tone = _make(
        tmp_path / "tone.mkv",
        "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=25:duration=2",
        "-f", "lavfi", "-i", "aevalsrc='if(gte(t,1),0.8*sin(2*PI*1000*t),0)':s=48000:d=2",
        "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le",
    )  # fmt: skip
    render.render([render.Cut(tone, Span.of("1", "1.4"), interlace="progressive")], tmp_path / "reel.mp4")
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp_path / "reel.mp4"), "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-"],
        check=True,
        capture_output=True,
    ).stdout
    loud = next(
        i for i in range(len(pcm) // 2) if abs(int.from_bytes(pcm[2 * i : 2 * i + 2], "little", signed=True)) > 8000
    )
    # 20 ms (960 samples) late before the trim; AAC smears an onset by a few dozen samples at most.
    assert loud < 200


def test_stream_container_picks_mp4_or_mkv():
    def _probe(streams):
        return media.Probe.from_json("x", {"format": {"duration": "10"}, "streams": streams})

    assert (
        render.stream_container(
            _probe([{"codec_type": "video", "codec_name": "h264"}, {"codec_type": "audio", "codec_name": "aac"}])
        )
        == render.MP4
    )
    assert render.stream_container(_probe([{"codec_type": "video", "codec_name": "h264"}])) == render.MP4
    assert (
        render.stream_container(
            _probe(
                [{"codec_type": "video", "codec_name": "dvvideo"}, {"codec_type": "audio", "codec_name": "pcm_s16le"}]
            )
        )
        == render.MKV
    )
    assert (
        render.stream_container(
            _probe([{"codec_type": "video", "codec_name": "h264"}, {"codec_type": "audio", "codec_name": "pcm_s16le"}])
        )
        == render.MKV
    )
    assert render.stream_container(_probe([])) == render.MKV


def test_stream_copy_command_and_empty_span():
    cmd0 = render.stream_copy_command("a.mp4", Span.of(0, 5), render.MP4)
    assert "-ss" not in cmd0
    assert cmd0[cmd0.index("-c") : cmd0.index("-f")] == ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    assert "-movflags" in cmd0
    assert cmd0[-1] == "pipe:1"

    cmd1 = render.stream_copy_command("a.mkv", Span.of("5/2", "15/2"), render.MKV)
    assert cmd1[cmd1.index("-ss") : cmd1.index("-ss") + 4] == ["-ss", "2.500000", "-to", "7.500000"]
    assert "-movflags" not in cmd1

    with pytest.raises(ValueError, match="non-empty"):
        render.stream_copy_command("a.mp4", Span.of(5, 5), render.MP4)


def test_stream_copy_streams_mp4_and_mkv_without_reencoding(sources, tmp_path):
    # H.264 + AAC -> fragmented MP4
    container, chunks = render.stream_copy(sources["a"], Span.of(1, 3))
    assert container == render.MP4
    out_mp4 = tmp_path / "cut.mp4"
    out_mp4.write_bytes(b"".join(chunks))
    probed = media.probe(out_mp4)
    assert probed.video is not None
    assert probed.video.codec == "h264"
    assert probed.audio is not None
    assert probed.audio.codec == "aac"
    assert probed.duration is not None
    assert 1.8 <= probed.duration <= 3.2

    # H.264 + PCM -> Matroska (PCM is not MP4-compatible)
    pcm_mkv = _make(
        tmp_path / "pcm.mkv",
        "-f", "lavfi", "-i", "color=c=black:size=160x120:rate=25:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
        "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le",
    )  # fmt: skip
    container2, chunks2 = render.stream_copy(pcm_mkv, Span.of(1, 2))
    assert container2 == render.MKV
    out_mkv = tmp_path / "cut.mkv"
    out_mkv.write_bytes(b"".join(chunks2))
    probed2 = media.probe(out_mkv)
    assert probed2.video is not None
    assert probed2.video.codec == "h264"
    assert probed2.audio is not None
    assert probed2.audio.codec == "pcm_s16le"


def test_stream_copy_early_close_and_error(sources, tmp_path):
    # Closing the iterator before the first next() still terminates ffmpeg and closes handles.
    _, unstarted = render.stream_copy(sources["a"], Span.of(0, 4), chunk_size=1024)
    unstarted.close()  # type: ignore[attr-defined]
    assert unstarted._proc.poll() is not None  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    assert list(unstarted) == []

    # Closing the iterator mid-stream stops ffmpeg cleanly without leaking.
    _, chunks = render.stream_copy(sources["a"], Span.of(0, 4), chunk_size=1024)
    first = next(chunks)
    assert len(first) > 0
    chunks.close()  # type: ignore[attr-defined]
    assert chunks._proc.poll() is not None  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]

    # Corrupt input fails before streaming starts.
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(media.MediaError, match="could not stream-copy"):
        render.stream_copy(bad, Span.of(0, 1), container=render.MP4)


def test_stream_copy_raises_on_midstream_nonzero_exit():
    import sys
    import tempfile

    # Real child process: emits bytes, writes an error to stderr, then exits 1.
    err = tempfile.TemporaryFile()  # noqa: SIM115 - owned and closed by _StreamChunks
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'partial'); sys.stdout.buffer.flush(); "
            "sys.stderr.write('corrupt packet\\n'); sys.exit(1)",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=err,
    )
    assert proc.stdout is not None
    first = proc.stdout.read(4)
    chunks = render._StreamChunks(proc, proc.stdout, err, first, 4, "x.mp4")  # pyright: ignore[reportPrivateUsage]
    assert next(chunks) == b"part"
    assert next(chunks) == b"ial"
    with pytest.raises(media.MediaError, match="corrupt packet"):
        next(chunks)


def _rms_s16(path: str) -> float:
    import array
    import math

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-"],
        check=True,
        capture_output=True,
    ).stdout
    samples = array.array("h")
    samples.frombytes(raw)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def test_audio_stems_mix_gain_mute_and_manifest(sources, tmp_path):
    stem_lo = _make(
        tmp_path / "stem_lo.flac",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=4",
        "-af",
        "volume=-12dB",
        "-c:a",
        "flac",
    )
    stem_hi = _make(
        tmp_path / "stem_hi.flac",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=4",
        "-af",
        "volume=-12dB",
        "-c:a",
        "flac",
    )

    # Multi-stem mix (unity sum via amix=normalize=0) + single-stem fast path + all-muted silence
    cuts = [
        render.Cut(
            sources["a"],
            Span.of("0.4", "1.4"),
            interlace="progressive",
            audio_stems=(
                render.AudioStem(stem_lo, gain_db=0.0),
                render.AudioStem(stem_hi, gain_db=-6.0),
            ),
        ),
        render.Cut(
            sources["a"],
            Span.of("1.4", "2.0"),
            interlace="progressive",
            gain_db=-3.0,
            audio_stems=(
                render.AudioStem(stem_lo, gain_db=0.0),
                render.AudioStem(stem_hi, mute=True),
            ),
        ),
        render.Cut(
            sources["a"],
            Span.of("2.0", "2.4"),
            interlace="progressive",
            audio_stems=(
                render.AudioStem(stem_lo, mute=True),
                render.AudioStem(stem_hi, mute=True),
            ),
        ),
    ]
    out_mix = tmp_path / "stems_mix.mp4"
    made = render.render(cuts, out_mix, output=render.Output(preset="ultrafast"))
    assert made.duration == Fraction(2, 1)
    assert abs(_samples(str(out_mix)) - made.duration * 48000) <= 1024
    # Manifest records audio_stems per cut cleanly
    assert made.cuts[0]["audio_stems"] == [
        {"path": stem_lo, "gain_db": 0.0, "mute": False},
        {"path": stem_hi, "gain_db": -6.0, "mute": False},
    ]
    assert made.cuts[2]["audio_stems"][0]["mute"] is True

    # Two equal stems mixed at unity should be ~+3 dB (~1.41x) louder than one stem alone (proves normalize=0)
    out_one = tmp_path / "one_stem.mp4"
    out_two = tmp_path / "two_stems.mp4"
    out_muted = tmp_path / "all_muted.mp4"
    render.render(
        [
            render.Cut(
                sources["a"], Span.of("0", "1"), interlace="progressive", audio_stems=(render.AudioStem(stem_lo),)
            )
        ],
        out_one,
        output=render.Output(preset="ultrafast"),
    )
    render.render(
        [
            render.Cut(
                sources["a"],
                Span.of("0", "1"),
                interlace="progressive",
                audio_stems=(render.AudioStem(stem_lo), render.AudioStem(stem_hi)),
            )
        ],
        out_two,
        output=render.Output(preset="ultrafast"),
    )
    render.render(
        [
            render.Cut(
                sources["a"],
                Span.of("0", "1"),
                interlace="progressive",
                audio_stems=(render.AudioStem(stem_lo, mute=True),),
            )
        ],
        out_muted,
        output=render.Output(preset="ultrafast"),
    )
    rms_one = _rms_s16(str(out_one))
    rms_two = _rms_s16(str(out_two))
    rms_muted = _rms_s16(str(out_muted))
    assert rms_muted < 5.0
    assert rms_one > 100.0
    # Uncorrelated equal-level sines sum in power (+3 dB -> sqrt(2) ~= 1.414x RMS); normalize=1 would give ~0.707x
    assert 1.25 <= rms_two / rms_one <= 1.60

    # Verify alimiter latency=1 keeps multi-stem onset aligned with single-stem onset (within <2 ms, not +5 ms late)
    impulse = _make(
        tmp_path / "impulse.flac",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='if(between(t,0.5,0.55),0.5*sin(2*PI*1000*t),0)':s=48000:d=2",
        "-c:a",
        "flac",
    )
    silence = _make(
        tmp_path / "silence.flac",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono",
        "-t",
        "2",
        "-c:a",
        "flac",
    )
    out_imp1 = tmp_path / "imp1.mp4"
    out_imp2 = tmp_path / "imp2.mp4"
    render.render(
        [
            render.Cut(
                sources["a"],
                Span.of("0", "1"),
                interlace="progressive",
                audio_stems=(render.AudioStem(impulse),),
            )
        ],
        out_imp1,
        output=render.Output(preset="ultrafast"),
    )
    render.render(
        [
            render.Cut(
                sources["a"],
                Span.of("0", "1"),
                interlace="progressive",
                audio_stems=(render.AudioStem(impulse), render.AudioStem(silence)),
            )
        ],
        out_imp2,
        output=render.Output(preset="ultrafast"),
    )

    def _first_loud_sample(path: str) -> int:
        import array

        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-"],
            check=True,
            capture_output=True,
        ).stdout
        buf = array.array("h")
        buf.frombytes(raw)
        return next(i for i, v in enumerate(buf) if abs(v) > 2000)

    # Without latency=1, attack=5 ms adds 240 samples of delay; with latency=1 they align within a few samples
    assert abs(_first_loud_sample(str(out_imp2)) - _first_loud_sample(str(out_imp1))) <= 48


def test_a_cut_look_changes_only_its_own_cut_and_the_manifest_says_so(sources, tmp_path):
    from strata_python import grade

    cube = tmp_path / "dark.cube"
    grade.write_cube(cube, lambda r, g, b: (r * 0.5, g * 0.5, b * 0.5), size=5)
    cuts = [
        render.Cut(sources["a"], Span.of("2", "60/25"), interlace="progressive", look=grade.Look(str(cube))),
        render.Cut(sources["a"], Span.of("2", "60/25"), interlace="progressive"),
    ]
    made = render.render(cuts, tmp_path / "r.mp4", output=render.Output(crf=0, preset="ultrafast"))

    def mean(frame: int) -> float:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(tmp_path / "r.mp4"), "-vf", f"select=eq(n\\,{frame}),format=gray",
             "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True,
        ).stdout  # fmt: skip
        return sum(raw) / len(raw)

    assert mean(0) < mean(10) * 0.75  # the first cut is darkened, the second (the same frames) is not
    assert "look" in made.cuts[0]
    assert "look" not in made.cuts[1]


def test_a_cut_look_at_half_strength_lands_between_and_leaves_no_file_behind(sources, tmp_path, monkeypatch):
    from strata_python import grade

    cube = tmp_path / "dark.cube"
    grade.write_cube(cube, lambda r, g, b: (r * 0.5, g * 0.5, b * 0.5), size=5)
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)  # the old bug wrote the mixed table here when nothing else needed a work folder

    def first_frame_mean(look):
        out = tmp_path / "h.mp4"
        render.render(
            [render.Cut(sources["a"], Span.of("2", "60/25"), interlace="progressive", look=look)],
            out,
            output=render.Output(crf=0, preset="ultrafast"),
        )
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "select=eq(n\\,0),format=gray", "-frames:v", "1",
             "-f", "rawvideo", "-"], capture_output=True, check=True,
        ).stdout  # fmt: skip
        return sum(raw) / len(raw)

    plain, half, full = (first_frame_mean(look) for look in (None, grade.Look(str(cube), 0.5), grade.Look(str(cube))))
    assert full < half < plain
    assert list(work.iterdir()) == []
