# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Reference-guided backing-track splitting for aligned audio tracks and stems.

Needs `strata-python[audio]` (`numpy`) and ffmpeg (via `strata_python.media.tool("ffmpeg")`) for decoding/encoding.

When recordings are aligned to a master reference track (e.g. live vocals or instruments recorded with a backing
track playing in the room), each recording picks up acoustic bleed from the reference track shaped by speaker
distance, room reverb, and microphone EQ.

This module decomposes an overlapping recording once into two exact additive halves:
- `clean`: the recording with the matched backing-track bleed removed (`strength=1.0`), and
- `bleed`: the exact complement (`mic - clean`), so `clean + bleed == mic`.

Because the split does not depend on a user's subtraction percentage `amount` in `[0.0, 1.0]`, live preview and
final renders can mix `clean + (1 - amount) * bleed` in real time with zero reprocessing.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import uuid
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from strata_python import media

__all__ = [
    "HOP",
    "N_FFT",
    "SR",
    "SUBTRACT_TIMEOUT_S",
    "decode_stereo",
    "encode_flac",
    "split_reference",
    "subtract_reference",
]

SR = 48000
N_FFT = 2048
HOP = 512
SUBTRACT_TIMEOUT_S = 180.0


def _stft(x: NDArray[np.float32], n_fft: int, hop: int) -> NDArray[np.complex64]:
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + max(0, (len(x) - n_fft) // hop)
    if n_frames == 0 or len(x) < n_fft:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.complex64)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop][:n_frames]
    return np.fft.rfft(frames * win[None, :], axis=1).astype(np.complex64)


def _istft(z: NDArray[np.complex64], n_samples: int, n_fft: int, hop: int) -> NDArray[np.float32]:
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.fft.irfft(z, n=n_fft, axis=1).astype(np.float32) * win[None, :]
    out = np.zeros(n_samples, dtype=np.float32)
    wsum = np.zeros(n_samples, dtype=np.float32)
    w2 = win * win
    for i in range(frames.shape[0]):
        pos = i * hop
        end = min(pos + n_fft, n_samples)
        length = end - pos
        out[pos:end] += frames[i, :length]
        wsum[pos:end] += w2[:length]
    return np.where(wsum > 1e-6, out / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)


def _shift_frames(px: NDArray[np.float32], lag: int) -> NDArray[np.float32]:
    if lag == 0:
        return px
    out = np.zeros_like(px)
    if lag > 0:
        out[lag:] = px[:-lag]
    else:
        out[:lag] = px[-lag:]
    return out


def _best_envelope_lag(py: NDArray[np.float32], px: NDArray[np.float32], max_lag: int) -> int:
    t_frames = py.shape[0]
    em = np.log1p(np.sum(py, axis=1) * 1e3)
    er = np.log1p(np.sum(px, axis=1) * 1e3)
    em_c = em - float(em.mean())
    er_c = er - float(er.mean())
    em_n = em_c / (float(np.linalg.norm(em_c)) + 1e-12)
    er_n = er_c / (float(np.linalg.norm(er_c)) + 1e-12)
    best_lag = 0
    best_c = -1.0
    for lag in range(-max_lag, max_lag + 1):
        a_m, b_m = max(0, lag), t_frames + min(0, lag)
        a_r, b_r = max(0, -lag), t_frames - max(0, lag)
        if b_m - a_m < 4:
            continue
        c = float(np.dot(em_n[a_m:b_m], er_n[a_r:b_r]))
        if c > best_c:
            best_c = c
            best_lag = lag
    return best_lag


def subtract_reference(
    mic: NDArray[np.float32],
    ref: NDArray[np.float32],
    *,
    strength: float,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop: int = HOP,
    sync_points: Sequence[Sequence[float]] | None = None,
) -> tuple[NDArray[np.float32], float]:
    """Suppress backing-track bleed from `ref` inside `mic` by `strength` in `[0.0, 1.0]`.

    Accepts 1D mono `(N,)` or 2D multi-channel `(C, N)` float32 arrays. The Wiener gain mask is estimated from the
    mono mix and applied identically to every channel to preserve stereo imaging. Returns `(cleaned, bleed_fraction)`.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return mic.copy(), 0.0

    is_1d = mic.ndim == 1
    mic_2d = mic[None, :] if is_1d else mic
    ref_mono = ref if ref.ndim == 1 else np.mean(ref, axis=0, dtype=np.float32)
    mic_mono = mic_2d[0] if mic_2d.shape[0] == 1 else np.mean(mic_2d, axis=0, dtype=np.float32)

    n = min(mic_mono.shape[0], ref_mono.shape[0])
    if n < n_fft:
        return mic.copy(), 0.0

    y_mono = _stft(mic_mono[:n], n_fft, hop)
    x_mono = _stft(ref_mono[:n], n_fft, hop)
    t_frames = min(y_mono.shape[0], x_mono.shape[0])
    if t_frames < 4:
        return mic.copy(), 0.0
    y_mono, x_mono = y_mono[:t_frames], x_mono[:t_frames]
    f_bins = y_mono.shape[1]

    py = (np.abs(y_mono) ** 2).astype(np.float32)
    px = (np.abs(x_mono) ** 2).astype(np.float32)

    # 1. Align reference STFT frames to mic STFT frames: piecewise-linear from `sync_points` if provided,
    #    followed by broadband log-energy envelope fine-lag alignment (catching acoustic room delay).
    if sync_points and len(sync_points) >= 2:
        pts_t = np.array([float(p[0]) for p in sync_points], dtype=np.float64)
        pts_off = np.array([float(p[1]) for p in sync_points], dtype=np.float64)
        frame_t = np.arange(t_frames, dtype=np.float64) * (hop / sr)
        shift_f = np.round(np.interp(frame_t, pts_t, pts_off) * (sr / hop)).astype(np.int64)
        src_idx = np.clip(np.arange(t_frames, dtype=np.int64) + shift_f, 0, t_frames - 1)
        px_base = px[src_idx]
        fine_lag = _best_envelope_lag(py, px_base, max(1, round(0.08 * sr / hop)))
        px_al = _shift_frames(px_base, fine_lag)
    else:
        best_lag = _best_envelope_lag(py, px, max(1, round(0.15 * sr / hop)))
        px_al = _shift_frames(px, best_lag)

    # 2. Room reverb decay envelope (~90 ms) on aligned reference power.
    decay = float(np.exp(-hop / (sr * 0.09)))
    px_rev = np.empty_like(px_al)
    px_rev[0] = px_al[0]
    for t in range(1, t_frames):
        px_rev[t] = np.maximum(px_al[t], decay * px_rev[t - 1])

    # 3. Estimate bleed transfer gain H^2(f) across ~24 log-spaced critical bands.
    edges = np.unique(np.concatenate([[0, 1], np.geomspace(2, f_bins, 25).astype(int), [f_bins]]))
    band_centers: list[float] = []
    band_h2: list[float] = []
    for a, b in itertools.pairwise(edges):
        a_i, b_i = int(a), int(b)
        if b_i <= a_i:
            continue
        yb = py[:, a_i:b_i].sum(axis=1)
        xb = px_rev[:, a_i:b_i].sum(axis=1)
        thresh = float(np.percentile(xb, 30)) + 1e-12
        active = xb > thresh
        h2 = 0.0
        if int(np.sum(active)) >= 8:
            ly = np.log1p(yb[active] * 1e4)
            lx = np.log1p(xb[active] * 1e4)
            ly = ly - float(ly.mean())
            lx = lx - float(lx.mean())
            r = float(np.dot(ly, lx) / (float(np.linalg.norm(ly)) * float(np.linalg.norm(lx)) + 1e-12))
            if r > 0.12:
                conf = min(1.0, (r - 0.12) / 0.35)
                mic_active = active & (yb > float(np.percentile(yb, 15)))
                if int(np.sum(mic_active)) >= 6:
                    ratio = float(np.median(yb[mic_active] / (xb[mic_active] + 1e-12)))
                    h2 = conf * ratio
        band_centers.append(0.5 * (a_i + b_i - 1))
        band_h2.append(h2)

    h2_bins = np.interp(np.arange(f_bins, dtype=np.float32), band_centers, band_h2).astype(np.float32)

    # 4. Wiener gain mask scaled by user strength (0..1), smoothed in time and frequency.
    p_bleed = h2_bins[None, :] * px_rev
    bleed_frac = float(np.sum(np.minimum(p_bleed, py)) / (float(np.sum(py)) + 1e-12))

    floor = 1.0 - 0.92 * s
    over = 1.5 * s
    gain = np.clip(1.0 - over * p_bleed / (py + 1e-10), floor, 1.0).astype(np.float32)
    if t_frames >= 3:
        gain[1:-1] = 0.25 * gain[:-2] + 0.5 * gain[1:-1] + 0.25 * gain[2:]
    fk = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    gain = np.apply_along_axis(lambda row: np.convolve(row, fk, mode="same"), 1, gain).astype(np.float32)

    # 5. Apply gain mask to every channel, preserving the first/last hop samples outside the Hann window.
    out_2d = mic_2d.copy()
    for ch in range(mic_2d.shape[0]):
        zc = _stft(mic_2d[ch, :n], n_fft, hop)[:t_frames]
        recon = _istft(zc * gain, n, n_fft, hop)
        edge = min(hop // 2, n // 4)
        out_2d[ch, edge : n - edge] = recon[edge : n - edge]
    return (out_2d[0] if is_1d else out_2d), bleed_frac


def split_reference(
    mic: NDArray[np.float32],
    ref: NDArray[np.float32],
    *,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop: int = HOP,
    sync_points: Sequence[Sequence[float]] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    """Decompose `mic` into `(clean, bleed, bleed_fraction)` where `clean + bleed == mic`."""
    clean, bleed_frac = subtract_reference(mic, ref, strength=1.0, sr=sr, n_fft=n_fft, hop=hop, sync_points=sync_points)
    bleed = (mic - clean).astype(np.float32)
    return clean, bleed, bleed_frac


def decode_stereo(
    path: str | os.PathLike[str],
    *,
    start: float = 0.0,
    duration: float,
    sr: int = SR,
    speed: float = 1.0,
    timeout: float = SUBTRACT_TIMEOUT_S,
) -> NDArray[np.float32]:
    """Decode stereo float32 PCM `(2, N)` from `path` via ffmpeg, optionally applying `atempo=speed`."""
    cmd: list[str] = [media.tool("ffmpeg"), "-nostdin", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-t", f"{max(0.01, duration):.6f}", "-i", os.fspath(path), "-vn"]
    if abs(speed - 1.0) >= 1e-5:
        cmd += ["-af", f"atempo={speed:.6f}"]
    cmd += ["-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    raw = subprocess.check_output(cmd, timeout=timeout)  # noqa: S603 - fixed ffmpeg argv
    interleaved = np.frombuffer(raw, dtype=np.float32)
    n_frames = len(interleaved) // 2
    if n_frames == 0:
        return np.zeros((2, 0), dtype=np.float32)
    return interleaved[: n_frames * 2].reshape(n_frames, 2).T.copy()


def encode_flac(
    audio: NDArray[np.float32],
    dest: str | os.PathLike[str],
    *,
    sr: int = SR,
    timeout: float = SUBTRACT_TIMEOUT_S,
) -> None:
    """Atomically encode stereo float32 PCM `(2, N)` to a FLAC file at `dest`."""
    dest_path = os.fspath(dest)
    parent = os.path.dirname(dest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{dest_path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.flac"
    clipped = np.clip(audio, -1.0, 1.0).T.astype(np.float32, copy=False)
    cmd = [
        media.tool("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(sr),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-c:a",
        "flac",
        tmp,
    ]
    try:
        subprocess.run(cmd, input=clipped.tobytes(), check=True, timeout=timeout)  # noqa: S603 - fixed ffmpeg argv
        os.replace(tmp, dest_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
