"""Which H.264 encoder an encode uses: the platform's hardware encoder when this ffmpeg has it and it works here, else software.

macOS has VideoToolbox, Windows and Linux have NVENC (when the ffmpeg build has it and a driver and card answer), and everything else
(anything missing) is software libx264, so an encode runs anywhere ffmpeg does. ffmpeg lists `h264_nvenc` whenever the build has it, even
on a PC with no NVIDIA card, and then every encode fails at its start, so a listed encoder is used only after a one-frame test encode
succeeds. `STRATA_ENCODER=software` forces software (a machine whose card should not be used, or a test that needs the same bytes
everywhere). Hardware encoders are not bit-exact with x264 and take a bitrate, not a CRF: a caller that promises the same bytes twice
(`render` with its default `encoder="software"`) never asks for them."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

ENV = "STRATA_ENCODER"
_NAMES = {"darwin": "h264_videotoolbox", "win32": "h264_nvenc", "linux": "h264_nvenc"}


@functools.cache
def _has(name: str) -> bool:
    try:
        # fixed commands: the only variable is an encoder name, which is searched for in the output, never passed in here
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-v", "quiet", "-encoders"],  # noqa: S607
            capture_output=True,
            timeout=20,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return f" {name} ".encode() in out


@functools.cache
def _works(name: str) -> bool:
    """Whether a one-frame test encode with `name` succeeds on this machine."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=256x256:r=1",
        "-frames:v",
        "1",
        "-c:v",
        name,
    ]
    try:
        return subprocess.run([*cmd, "-f", "null", "-"], capture_output=True, timeout=30, check=False).returncode == 0  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return False


def hardware_h264(platform: str | None = None) -> str | None:
    """The platform's hardware H.264 encoder (`h264_videotoolbox`, `h264_nvenc`) if this ffmpeg has it and it encodes here, else None.
    `STRATA_ENCODER=software` gives None."""
    if os.environ.get(ENV) == "software":
        return None
    name = _NAMES.get(platform or sys.platform)
    return name if name is not None and _has(name) and _works(name) else None


def video_args(encoder: str, *, preset: str, crf: int, bitrate: str) -> tuple[list[str], str]:
    """The ffmpeg video-encoder options for `encoder` (`"software"` or `"auto"`) and the name of the encoder they select. Software is
    x264 at `preset` and `crf`; hardware is the platform's encoder at `bitrate` (VideoToolbox with its realtime hint off, NVENC with its
    fastest preset) and falls back to software when there is none. ValueError for another word."""
    if encoder not in ("software", "auto"):
        raise ValueError(f"an encoder is 'software' or 'auto', not {encoder!r}")
    hw = hardware_h264() if encoder == "auto" else None
    if hw is None:
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)], "libx264"
    if hw.endswith("videotoolbox"):
        return ["-c:v", hw, "-b:v", bitrate, "-profile:v", "high"], hw
    return ["-c:v", hw, "-preset", "p1", "-b:v", bitrate, "-profile:v", "high"], hw
