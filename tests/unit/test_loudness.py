"""Unit tests for `strata_python.loudness` (ITU-R BS.1770 integrated LUFS measurement and normalization math)."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from strata_python import loudness, media

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
_FFMPEG_SKIP = pytest.mark.skipif(
    not HAVE_FFMPEG and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)


def _make_media(out: Path, *args: str) -> Path:
    if not HAVE_FFMPEG:
        pytest.fail("ffmpeg and ffprobe must be installed for this test")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return out


def test_constants() -> None:
    assert loudness.DEFAULT_TARGET_LUFS == -16.0
    assert loudness.MAX_NORMALIZE_BOOST_DB == 18.0
    assert loudness.MIN_NORMALIZE_CUT_DB == -24.0


def test_normalize_gain_db_basic_and_clamping() -> None:
    assert loudness.normalize_gain_db(-16.0) == 0.0
    assert loudness.normalize_gain_db(-22.346) == 6.35
    assert loudness.normalize_gain_db(-10.25) == -5.75
    # Clamped to default [+18.0, -24.0].
    assert loudness.normalize_gain_db(-50.0) == loudness.MAX_NORMALIZE_BOOST_DB
    assert loudness.normalize_gain_db(20.0) == loudness.MIN_NORMALIZE_CUT_DB
    # Custom target and bounds.
    assert loudness.normalize_gain_db(-20.0, target_lufs=-14.0) == 6.0
    assert loudness.normalize_gain_db(-40.0, -14.0, max_boost_db=10.0) == 10.0
    assert loudness.normalize_gain_db(0.0, -14.0, min_cut_db=-6.0) == -6.0


def test_normalize_gain_db_missing_or_non_finite() -> None:
    assert loudness.normalize_gain_db(None) == 0.0
    assert loudness.normalize_gain_db(float("nan")) == 0.0
    assert loudness.normalize_gain_db(float("inf")) == 0.0
    assert loudness.normalize_gain_db(float("-inf")) == 0.0
    assert loudness.normalize_gain_db(-20.0, target_lufs=float("nan")) == 0.0
    assert loudness.normalize_gain_db(-20.0, target_lufs=float("inf")) == 0.0


def test_post_subtract_lufs_endpoints_and_interpolation() -> None:
    # Exact endpoints.
    assert loudness.post_subtract_lufs(-14.0, -20.0, 0.0) == -14.0
    assert loudness.post_subtract_lufs(-14.0, -20.0, -0.5) == -14.0
    assert loudness.post_subtract_lufs(-14.0, -20.0, float("nan")) == -14.0
    assert loudness.post_subtract_lufs(-14.0, -20.0, 1.0) == -20.0
    assert loudness.post_subtract_lufs(-14.0, -20.0, 1.5) == -20.0

    # Missing / non-finite fallbacks.
    assert loudness.post_subtract_lufs(-14.0, None, 0.5) == -14.0
    assert loudness.post_subtract_lufs(-14.0, float("nan"), 0.5) == -14.0
    assert loudness.post_subtract_lufs(None, -20.0, 0.5) == -20.0
    assert loudness.post_subtract_lufs(float("inf"), -20.0, 0.5) == -20.0
    assert loudness.post_subtract_lufs(None, None, 0.5) is None

    # Intermediate amount interpolates bleed power by (1 - amount)^2.
    mid = loudness.post_subtract_lufs(-14.0, -20.0, 0.5)
    assert mid is not None
    expected_p = 10.0 ** (-20.0 / 10.0) + 0.25 * (10.0 ** (-14.0 / 10.0) - 10.0 ** (-20.0 / 10.0))
    assert mid == round(10.0 * math.log10(expected_p), 2)
    assert -20.0 < mid < -14.0

    # Clean louder than full: bleed power is clamped at 0 -> clean_lufs.
    assert loudness.post_subtract_lufs(-22.0, -18.0, 0.5) == -18.0


def test_measure_lufs_invalid_window_and_tool_errors(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.wav"
    assert loudness.measure_lufs(dummy, start_s=5.0, end_s=5.0) is None
    assert loudness.measure_lufs(dummy, start_s=5.0, end_s=2.0) is None
    assert loudness.measure_lufs(dummy, end_s=0.0) is None

    # Missing ffmpeg tool returns None instead of raising.
    media.configure(ffmpeg="/nonexistent-ffmpeg-for-loudness-test")
    try:
        assert loudness.measure_lufs(dummy) is None
    finally:
        media.configure(ffmpeg=None)

    # Subprocess error / timeout returns None instead of raising.
    with mock.patch.object(media, "tool", return_value="ffmpeg"):
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1.0)):
            assert loudness.measure_lufs(dummy, timeout_s=1.0) is None
        with mock.patch.object(subprocess, "run", side_effect=OSError("boom")):
            assert loudness.measure_lufs(dummy) is None


@_FFMPEG_SKIP
def test_measure_lufs_real_audio_and_windowing(tmp_path: Path) -> None:
    loud = _make_media(
        tmp_path / "loud.wav",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=48000:duration=2",
        "-af",
        "volume=0.5",
    )
    quiet = _make_media(
        tmp_path / "quiet.wav",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=48000:duration=2",
        "-af",
        "volume=0.125",
    )
    silent = _make_media(
        tmp_path / "silent.wav",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono",
        "-t",
        "2",
    )
    # 1.5s silence followed by 1.5s 1 kHz tone.
    split = _make_media(
        tmp_path / "split.wav",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=48000:duration=1.5",
        "-filter_complex",
        "[0:a][1:a]concat=n=2:v=0:a=1",
    )
    video_only = _make_media(
        tmp_path / "video_only.mp4",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:size=64x64:rate=10:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    )

    loud_lufs = loudness.measure_lufs(loud)
    quiet_lufs = loudness.measure_lufs(str(quiet))
    assert loud_lufs is not None
    assert quiet_lufs is not None
    # Amplitude ratio 0.5 / 0.125 = 4 -> 12.04 dB difference.
    assert abs((loud_lufs - quiet_lufs) - 12.04) < 0.5

    assert loudness.measure_lufs(silent) is None
    assert loudness.measure_lufs(video_only) is None
    assert loudness.measure_lufs(tmp_path / "does-not-exist.wav") is None

    # Windowed measurement: silent first half -> None, toned second half -> finite LUFS.
    assert loudness.measure_lufs(split, start_s=0.0, end_s=1.2) is None
    tone_half = loudness.measure_lufs(split, start_s=1.6, end_s=2.9)
    assert tone_half is not None
    assert -30.0 < tone_half < -10.0
