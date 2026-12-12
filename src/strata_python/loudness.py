"""ITU-R BS.1770 integrated loudness (LUFS) measurement via ffmpeg `ebur128` and normalization math.

Pure measurement and gain calculations with no database or app-specific cache: apps that want disk caching wrap
`measure_lufs` in their own cache layer, while sharing the same target loudness, clamp bounds, and post-subtraction
loudness interpolation across live preview and offline renders.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess

from strata_python import media

DEFAULT_TARGET_LUFS = -16.0
MAX_NORMALIZE_BOOST_DB = 18.0
MIN_NORMALIZE_CUT_DB = -24.0

# ffmpeg's ebur128 reports -70.0 LUFS for digital silence.
_SILENCE_LUFS_THRESHOLD = -69.5
_INTEGRATED_RE = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS\b")
log = logging.getLogger(__name__)


def measure_lufs(
    path: str | os.PathLike[str],
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    timeout_s: float = 120.0,
) -> float | None:
    """Measure ITU-R BS.1770 integrated loudness (LUFS) of `path` via ffmpeg `ebur128`.

    Optionally restricts measurement to `[start_s, end_s)`. Returns `None` if the audio is silent (`<= -69.5 LUFS`),
    the requested window has non-positive duration, or ffmpeg cannot read/measure the file.
    """
    eff_start = max(0.0, float(start_s)) if start_s is not None else 0.0
    dur: float | None = None
    if end_s is not None:
        dur = float(end_s) - eff_start
        if dur <= 0.0:
            return None

    file_path = os.fspath(path)
    try:
        exe = media.tool("ffmpeg")
    except media.MediaError as exc:
        log.warning("loudness measurement unavailable for %s: %s", file_path, exc)
        return None

    # Use subprocess directly rather than media.ffmpeg because media.ffmpeg sets `-v error` (suppressing ebur128's
    # info-level summary) and discards stderr on exit 0.
    cmd: list[str] = [exe, "-nostdin", "-hide_banner", "-v", "info"]
    if eff_start > 0.0:
        cmd += ["-ss", f"{eff_start:.6f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.6f}"]
    cmd += ["-i", file_path, "-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"]

    try:
        proc = subprocess.run(  # noqa: S603 - fixed ffmpeg argv
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("loudness measurement failed for %s: %s", file_path, exc)
        return None

    matches = _INTEGRATED_RE.findall(proc.stderr or "")
    if not matches:
        return None
    val = float(matches[-1])
    if not math.isfinite(val) or val <= _SILENCE_LUFS_THRESHOLD:
        return None
    return round(val, 2)


def normalize_gain_db(
    measured_lufs: float | None,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    *,
    max_boost_db: float = MAX_NORMALIZE_BOOST_DB,
    min_cut_db: float = MIN_NORMALIZE_CUT_DB,
) -> float:
    """Gain offset in dB that brings `measured_lufs` to `target_lufs`, clamped to `[min_cut_db, max_boost_db]`.

    Returns `0.0` when `measured_lufs` is `None` or non-finite.
    """
    if measured_lufs is None or not math.isfinite(measured_lufs) or not math.isfinite(target_lufs):
        return 0.0
    delta = target_lufs - measured_lufs
    return round(max(min_cut_db, min(max_boost_db, delta)), 2)


def post_subtract_lufs(full_lufs: float | None, clean_lufs: float | None, amount: float) -> float | None:
    """Estimate post-subtraction integrated loudness (LUFS) of `clean + (1 - amount) * bleed`.

    Exact at `amount = 0` (`full_lufs`) and `amount = 1` (`clean_lufs`), interpolating bleed power by `(1 - amount)^2`.
    """
    a_raw = float(amount)
    a = 0.0 if not math.isfinite(a_raw) else max(0.0, min(1.0, a_raw))
    if a <= 0.0 or clean_lufs is None or not math.isfinite(clean_lufs):
        return full_lufs
    if full_lufs is None or not math.isfinite(full_lufs) or a >= 1.0:
        return clean_lufs
    p_full = 10.0 ** (full_lufs / 10.0)
    p_clean = 10.0 ** (clean_lufs / 10.0)
    p_post = p_clean + ((1.0 - a) ** 2) * max(0.0, p_full - p_clean)
    return round(10.0 * math.log10(max(1e-10, p_post)), 2)
