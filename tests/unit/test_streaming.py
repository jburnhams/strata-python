"""streaming against the real ffmpeg on tiny generated files (software encoding, so the same everywhere)."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from strata_python import media, streaming


def make(path, *args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("film") / "film.mkv"
    make(
        path,
        "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=10",
        "-f", "lavfi", "-i", "sine=duration=10",
        "-c:v", "mpeg4", "-c:a", "aac",
    )  # fmt: skip
    return str(path)


@pytest.fixture
def hls(tmp_path):
    made = streaming.OnDemandHls(tmp_path / "cache", encoder="software")
    yield made
    made.close()


def source(width, height, **kw):
    values = {"path": "f", "key": "k", "duration": 10.0, "video": "h264", "audio": "aac", "hdr": False, "bit_rate": 1}
    return streaming.Source(width=width, height=height, **{**values, **kw})


@pytest.mark.parametrize(
    ("size", "names"),
    [
        ((3840, 2160), ["2160p", "1440p", "1080p", "720p", "480p", "360p", "240p"]),
        ((1080, 1920), ["1080p", "720p", "480p", "360p", "240p"]),
        ((1920, 800), ["1080p", "720p", "480p", "360p", "240p"]),
        ((720, 576), ["720p", "480p", "360p", "240p"]),
        ((160, 120), ["240p"]),
    ],
)
def test_the_ladder_stops_at_the_sources_size(size, names):
    assert [r.name for r in streaming.renditions(source(*size))] == names


def test_playlists_list_everything_up_front():
    s = source(1920, 1080, duration=10.5)
    master = streaming.master_playlist(s)
    assert master.splitlines()[3].endswith('NAME="720p"')  # where the player starts
    assert "RESOLUTION=1920x1080" in master
    listed = streaming.media_playlist(s)
    assert listed.count("#EXTINF") == 3
    assert "#EXTINF:2.500," in listed
    assert listed.endswith("#EXT-X-ENDLIST\n")
    assert [r.name for r in streaming.renditions(source(0, 0, video=None))] == ["audio"]


def test_hdr_is_tone_mapped_and_a_size_is_never_enlarged():
    assert "tonemap" in streaming.video_filters(1080, hdr=True)
    assert streaming.video_filters(720).startswith("scale=")
    assert streaming.event_hls_args()[-1] == "index.m3u8"


def test_segments_are_made_where_they_are_asked_for(hls, film):
    s = hls.source(film)
    assert (s.width, s.height, s.video, s.audio, s.hdr) == (640, 360, "mpeg4", "aac", False)
    assert hls.source(film) is s
    last = hls.segment(s, "240p", 2)  # seeking straight to the end
    info = media.probe(last)
    assert info.video is not None
    assert (info.video.codec, info.video.height) == ("h264", 240)
    assert float(info.raw["format"]["start_time"]) == pytest.approx(8, abs=0.2)
    first = hls.segment(s, "240p", 0)
    assert media.probe(first).duration == pytest.approx(4, abs=0.2)
    assert hls.segment(s, "240p", 1) == os.path.join(os.path.dirname(first), "seg_00001.ts")


def test_an_unknown_quality_or_index_is_refused(hls, film):
    s = hls.source(film)
    for rendition, index in [("1080p", 0), ("240p", 3), ("240p", -1)]:
        with pytest.raises(KeyError):
            hls.segment(s, rendition, index)


def test_sound_alone(hls, tmp_path):
    tone = tmp_path / "tone.wav"
    make(tone, "-f", "lavfi", "-i", "sine=duration=3")
    s = hls.source(str(tone))
    info = media.probe(hls.segment(s, "audio", 0))
    assert info.video is None
    assert info.audio is not None


def test_a_conversion_nobody_wants_is_stopped_and_the_cache_is_kept_small(hls, film):
    s = hls.source(film)
    hls.segment(s, "240p", 0)
    hls.idle_s = 0
    time.sleep(0.05)
    hls.reap()
    assert hls.running() == []
    hls.limit_bytes = 0
    hls.evict()
    assert os.listdir(hls.cache_dir) == []


def test_a_file_ffmpeg_cannot_convert_says_why(tmp_path, film):
    hls = streaming.OnDemandHls(tmp_path / "c", hardware=lambda: None)
    broken = tmp_path / "gone.mkv"
    broken.write_bytes(Path(film).read_bytes())
    s = hls.source(str(broken))
    broken.write_bytes(b"not a film")
    with pytest.raises(streaming.StreamError, match="could not convert"):
        hls.segment(s, "240p", 0)
    hls.close()
    with pytest.raises(streaming.StreamError, match="stopping"):
        hls.segment(s, "240p", 0)


def test_a_card_that_fails_falls_back_to_software(tmp_path, film):
    hls = streaming.OnDemandHls(tmp_path / "c", hardware=lambda: "h264_nope")
    try:
        assert os.path.exists(hls.segment(hls.source(film), "240p", 0))
        assert hls.encoder() is None
    finally:
        hls.close()


def test_a_file_that_is_not_media_is_refused(tmp_path):
    (tmp_path / "x.mp4").write_text("#EXTM3U\n/etc/passwd\n")
    with pytest.raises(media.MediaError):
        streaming.read_source(str(tmp_path / "x.mp4"))


def test_a_quarter_turned_video_is_measured_upright(tmp_path, film):
    turned = tmp_path / "turned.mp4"
    make(turned, "-display_rotation", "90", "-i", film, "-c", "copy")
    s = streaming.read_source(str(turned))
    assert (s.width, s.height) == (360, 640)


def test_the_longest_idle_conversion_makes_way_and_a_stuck_one_times_out(tmp_path, film):
    hls = streaming.OnDemandHls(tmp_path / "c", encoder="software", max_running=1)
    try:
        s = hls.source(film)
        hls.segment(s, "240p", 0)
        hls.segment(s, "360p", 0)
        assert [slot.split("/")[1] for slot in hls.running()] in (["360p"], [])
    finally:
        hls.close()
    hurried = streaming.OnDemandHls(tmp_path / "d", encoder="software", wait_s=0)
    try:
        with pytest.raises(streaming.StreamError, match="not ready"):
            hurried.segment(s, "240p", 2)
    finally:
        hurried.close()
