"""hwenc: which H.264 encoder an encode uses. Hardware (a card, a driver) is a true external, so its two probes are stood in for here;
the real encode with `encoder="auto"` on this machine is in test_render.py."""

import pytest

from strata_python import hwenc


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(hwenc.ENV, raising=False)


def _probes(monkeypatch, *, has: bool, works: bool) -> None:
    monkeypatch.setattr(hwenc, "_has", lambda name: has)
    monkeypatch.setattr(hwenc, "_works", lambda name: works)


def test_each_platform_names_its_own_hardware_encoder(monkeypatch):
    _probes(monkeypatch, has=True, works=True)
    assert hwenc.hardware_h264("darwin") == "h264_videotoolbox"
    assert hwenc.hardware_h264("win32") == "h264_nvenc"
    assert hwenc.hardware_h264("linux") == "h264_nvenc"
    assert hwenc.hardware_h264("freebsd") is None


def test_a_listed_encoder_that_does_not_encode_here_is_not_used(monkeypatch):
    _probes(monkeypatch, has=True, works=False)  # NVENC in the build, no card or driver
    assert hwenc.hardware_h264("win32") is None
    _probes(monkeypatch, has=False, works=True)
    assert hwenc.hardware_h264("win32") is None


def test_the_environment_forces_software(monkeypatch):
    _probes(monkeypatch, has=True, works=True)
    monkeypatch.setenv(hwenc.ENV, "software")
    assert hwenc.hardware_h264("darwin") is None


def test_video_args_are_x264_at_a_crf_or_the_hardware_encoder_at_a_bitrate(monkeypatch):
    _probes(monkeypatch, has=True, works=True)
    monkeypatch.setattr(hwenc.sys, "platform", "win32")
    soft, name = hwenc.video_args("software", preset="slow", crf=20, bitrate="3M")
    assert (soft, name) == (["-c:v", "libx264", "-preset", "slow", "-crf", "20"], "libx264")
    nv, name = hwenc.video_args("auto", preset="slow", crf=20, bitrate="3M")
    assert (name, nv[:2], "3M" in nv, "-crf" in nv) == ("h264_nvenc", ["-c:v", "h264_nvenc"], True, False)
    monkeypatch.setattr(hwenc.sys, "platform", "darwin")
    vt, name = hwenc.video_args("auto", preset="slow", crf=20, bitrate="3M")
    assert (name, "-preset" in vt) == ("h264_videotoolbox", False)
    monkeypatch.setattr(hwenc.sys, "platform", "freebsd")
    assert hwenc.video_args("auto", preset="slow", crf=20, bitrate="3M")[1] == "libx264"  # no hardware: software
    with pytest.raises(ValueError, match="'software' or 'auto'"):
        hwenc.video_args("gpu", preset="slow", crf=20, bitrate="3M")


def test_the_real_probes_answer_on_this_machine():
    hwenc._has.cache_clear()  # pyright: ignore[reportPrivateUsage]
    hwenc._works.cache_clear()  # pyright: ignore[reportPrivateUsage]
    assert hwenc._has("libx264") is True  # pyright: ignore[reportPrivateUsage]
    assert hwenc._has("no_such_encoder") is False  # pyright: ignore[reportPrivateUsage]
    assert hwenc._works("libx264") is True  # pyright: ignore[reportPrivateUsage]
    assert hwenc._works("no_such_encoder") is False  # pyright: ignore[reportPrivateUsage]
