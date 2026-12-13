"""Frame-exact smart-cut: planning and real-ffmpeg verification on mid-GOP H.264, NTSC, and intra-only FFV1."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from strata_python import media, mediatime, render


def _make_colour_video(
    out: Path,
    *,
    fps: str = "25",
    codec: str = "libx264",
    audio: bool = True,
    keyint: int = 60,
    seg_frames: tuple[int, int, int] = (50, 100, 50),
) -> None:
    """Create a 3-shot colour-coded video: RED (`seg_frames[0]`), GREEN (`seg_frames[1]`), BLUE (`seg_frames[2]`)."""
    rate = mediatime.Rate.parse(fps)
    r_str = str(rate.fps)
    a, b, c = seg_frames
    d_a, d_b, d_c = float(rate.time_of(a)), float(rate.time_of(b)), float(rate.time_of(c))
    total_d = float(rate.time_of(a + b + c))
    cmd = [
        media.tool("ffmpeg"),
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=red:s=160x120:r={r_str}:d={d_a:.6f}",
        "-f",
        "lavfi",
        "-i",
        f"color=c=green:s=160x120:r={r_str}:d={d_b:.6f}",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=160x120:r={r_str}:d={d_c:.6f}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={total_d:.6f}"]
    cmd += [
        "-filter_complex",
        f"[0:v]trim=end_frame={a},setpts=PTS-STARTPTS[v0];"
        f"[1:v]trim=end_frame={b},setpts=PTS-STARTPTS[v1];"
        f"[2:v]trim=end_frame={c},setpts=PTS-STARTPTS[v2];"
        "[v0][v1][v2]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
    ]
    if audio:
        cmd += ["-map", "3:a"]
    if codec == "libx264":
        cmd += [
            "-c:v",
            "libx264",
            "-g",
            str(keyint),
            "-keyint_min",
            str(keyint),
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        cmd += ["-c:v", codec, "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac" if out.suffix == ".mp4" else "pcm_s16le"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)


def _decode_rgb_frames(path: Path, width: int = 160, height: int = 120) -> list[tuple[int, int, int]]:
    raw = subprocess.check_output(
        [media.tool("ffmpeg"), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    stride = width * height * 3
    n = len(raw) // stride
    # Sample center pixel of each decoded frame.
    center = (height // 2 * width + width // 2) * 3
    return [(raw[i * stride + center], raw[i * stride + center + 1], raw[i * stride + center + 2]) for i in range(n)]


def test_plan_smart_cut_modes():
    r25 = mediatime.Rate.parse("25/1")
    kfs = [0, 60, 120, 180]

    # Intra-only codec -> pure copy.
    p_intra = render.plan_smart_cut(50, 150, keyframe_frames=[], total_frames=200, codec="prores", rate=r25)
    assert p_intra.mode == "copy"
    assert p_intra.middle == (50, 150)

    # Mid-GOP start and end -> smart cut (head + middle + tail).
    p_smart = render.plan_smart_cut(50, 150, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)
    assert p_smart.mode == "smart"
    assert p_smart.head == (50, 60)
    assert p_smart.middle == (60, 120)
    assert p_smart.tail == (120, 150)

    # Mid-GOP start to EOF -> head + middle, no tail.
    p_eof = render.plan_smart_cut(50, 200, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)
    assert p_eof.mode == "smart"
    assert p_eof.head == (50, 60)
    assert p_eof.middle == (60, 200)
    assert p_eof.tail is None

    # Keyframe-aligned start & end -> pure copy.
    p_copy = render.plan_smart_cut(60, 120, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)
    assert p_copy.mode == "copy"
    assert p_copy.middle == (60, 120)

    # Single-GOP short span -> full re-encode.
    p_short = render.plan_smart_cut(50, 58, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)
    assert p_short.mode == "reencode"
    assert p_short.head == (50, 58)

    # Non-smart codec -> full re-encode.
    p_vp9 = render.plan_smart_cut(50, 150, keyframe_frames=kfs, total_frames=200, codec="vp9", rate=r25)
    assert p_vp9.mode == "reencode"

    with pytest.raises(ValueError, match="non-empty"):
        render.plan_smart_cut(50, 50, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)
    with pytest.raises(ValueError, match="non-empty"):
        render.plan_smart_cut(-1, 50, keyframe_frames=kfs, total_frames=200, codec="h264", rate=r25)


def test_smart_cut_h264_mid_gop_is_frame_exact(tmp_path: Path):
    src = tmp_path / "src.mp4"
    _make_colour_video(src, fps="25/1", codec="libx264", audio=True, keyint=60, seg_frames=(50, 100, 50))

    # Mid-GOP cut [50, 150): 100 GREEN frames, zero RED or BLUE bleed.
    out = tmp_path / "green.mp4"
    plan = render.smart_cut(src, 50, 150, out)
    assert plan.mode == "smart"
    assert plan.head == (50, 60)
    assert plan.middle == (60, 120)
    assert plan.tail == (120, 150)

    pixels = _decode_rgb_frames(out)
    assert len(pixels) == 100
    assert all(g > r + 50 and g > b + 50 for r, g, b in pixels)
    probed = media.probe(out)
    assert probed.audio is not None
    assert probed.duration is not None
    assert abs(probed.duration - 4.0) < 0.15

    # Single-GOP short cut [50, 58): 8 GREEN frames via reencode path.
    short_out = tmp_path / "short.mp4"
    short_plan = render.smart_cut(src, 50, 58, short_out)
    assert short_plan.mode == "reencode"
    short_pixels = _decode_rgb_frames(short_out)
    assert len(short_pixels) == 8
    assert all(g > r + 50 and g > b + 50 for r, g, b in short_pixels)

    # Keyframe-aligned cut [60, 120): 60 GREEN frames via pure copy path.
    copy_out = tmp_path / "copy.mp4"
    copy_plan = render.smart_cut(src, 60, 120, copy_out)
    assert copy_plan.mode == "copy"
    copy_pixels = _decode_rgb_frames(copy_out)
    assert len(copy_pixels) == 60
    assert all(g > r + 50 and g > b + 50 for r, g, b in copy_pixels)


def test_smart_cut_ntsc_and_ffv1_and_streaming(tmp_path: Path):
    # Fractional NTSC 30000/1001 H.264 (silent) mid-GOP cut.
    ntsc = tmp_path / "ntsc.mp4"
    _make_colour_video(ntsc, fps="30000/1001", codec="libx264", audio=False, keyint=60, seg_frames=(50, 100, 50))
    ntsc_out = tmp_path / "ntsc_green.mp4"
    plan = render.smart_cut(ntsc, 50, 150, ntsc_out)
    assert plan.mode == "smart"
    pixels = _decode_rgb_frames(ntsc_out)
    assert len(pixels) == 100
    assert all(g > r + 50 and g > b + 50 for r, g, b in pixels)

    # FFV1 MKV (default GOP 12) cut: smart-cut with lossless FFV1 edge + copied middle, zero stray frames.
    ffv1 = tmp_path / "tape.mkv"
    _make_colour_video(ffv1, fps="25/1", codec="ffv1", audio=True, seg_frames=(20, 40, 20))
    ffv1_out = tmp_path / "tape_green.mkv"
    ffv1_plan = render.smart_cut(ffv1, 20, 60, ffv1_out)
    assert ffv1_plan.mode == "smart"
    ffv1_pixels = _decode_rgb_frames(ffv1_out)
    assert len(ffv1_pixels) == 40
    assert all(g > r + 50 and g > b + 50 for r, g, b in ffv1_pixels)

    # stream_smart_cut yields complete bytes and cleans up its temp directory.
    container, chunks = render.stream_smart_cut(ntsc, 50, 150)
    assert container == render.MP4
    tmp_dir_path = Path(chunks._tmp.name)  # type: ignore[attr-defined]
    assert tmp_dir_path.is_dir()
    data = b"".join(chunks)
    assert len(data) > 0
    assert not tmp_dir_path.exists()

    # Early close() also cleans up temp directory without reading all chunks.
    _, chunks2 = render.stream_smart_cut(ntsc, 50, 58)
    tmp_dir_path2 = Path(chunks2._tmp.name)  # type: ignore[attr-defined]
    assert tmp_dir_path2.is_dir()
    chunks2.close()  # type: ignore[attr-defined]
    assert not tmp_dir_path2.exists()
    assert list(chunks2) == []

    # Nonpositive chunk_size is rejected before rendering.
    with pytest.raises(ValueError, match="chunk_size"):
        render.stream_smart_cut(ntsc, 50, 58, chunk_size=0)


def test_smart_cut_fallback_and_nonzero_start_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "src.mp4"
    _make_colour_video(src, fps="25/1", codec="libx264", audio=True, keyint=60, seg_frames=(50, 100, 50))

    # Forced failure during smart-cut mux falls back cleanly to full frame-exact re-encode.
    real_run = render._run_ffmpeg  # pyright: ignore[reportPrivateUsage]

    def fail_on_mux(cmd: list[str], label: str, *, timeout: float = 600.0) -> None:
        if label == "smart-cut mux":
            raise media.MediaError("simulated concat failure")
        real_run(cmd, label, timeout=timeout)

    monkeypatch.setattr(render, "_run_ffmpeg", fail_on_mux)
    fb_out = tmp_path / "fallback.mp4"
    fb_plan = render.smart_cut(src, 50, 150, fb_out)
    assert fb_plan.mode == "reencode"
    fb_pixels = _decode_rgb_frames(fb_out)
    assert len(fb_pixels) == 100
    assert all(g > r + 50 and g > b + 50 for r, g, b in fb_pixels)
    monkeypatch.undo()

    # Source with a non-zero container start_time (-itsoffset 2): cutting [50, 150) still extracts exact GREEN frames.
    shifted = tmp_path / "shifted.mkv"
    subprocess.run(
        [media.tool("ffmpeg"), "-v", "error", "-y", "-itsoffset", "2", "-i", str(src), "-c", "copy", str(shifted)],
        check=True,
    )
    shifted_out = tmp_path / "shifted_green.mkv"
    render.smart_cut(shifted, 50, 150, shifted_out)
    shifted_pixels = _decode_rgb_frames(shifted_out)
    assert len(shifted_pixels) == 100
    assert all(g > r + 50 and g > b + 50 for r, g, b in shifted_pixels)
