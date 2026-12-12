"""Unit tests for `strata_python.audio_align` (GCC-PHAT, Chroma CENS, transcript bigrams, sync curves, decode_mono)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from strata_python import audio_align, media


def _rng_wave(seed: int, seconds: float, sr: int = audio_align.SR) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * sr)) * 0.2).astype(np.float32)


def _melody_wave(
    notes: list[tuple[float, float]], *, sr: int = audio_align.SR, harmonic: float = 0.0
) -> NDArray[np.float32]:
    """Synthesize a sequence of `(midi_note, duration_s)` tones; varying `harmonic` changes timbre."""
    parts: list[NDArray[np.float32]] = []
    for midi, dur in notes:
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        sig = np.sin(2.0 * np.pi * f0 * t)
        if harmonic:
            sig = 0.4 * np.sin(2.0 * np.pi * f0 * t + 1.2) + harmonic * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.7)
        parts.append((sig * 0.3).astype(np.float32))
    return np.concatenate(parts)


def test_align_pair_gcc_phat_locks_preroll_and_delayed_signals() -> None:
    ref = _rng_wave(1, 20.0)
    # Clip starts 3.25s BEFORE ref (pre-roll), then contains ref[0:16.75] + background noise.
    preroll = _rng_wave(2, 3.25)
    body = ref[: int(16.75 * audio_align.SR)] + _rng_wave(3, 16.75) * 0.4
    clip = np.concatenate([preroll, body]).astype(np.float32)

    offset_s, method, conf, applied, detail = audio_align.align_pair(ref, clip)
    assert applied is True
    assert method == "gcc-phat"
    assert abs(offset_s - (-3.25)) < 0.01
    assert conf >= audio_align.GCC_MIN_SNR
    assert detail is None

    # Clip starts 2.5s AFTER ref (positive offset).
    delayed = (ref[int(2.5 * audio_align.SR) :] + _rng_wave(4, 17.5) * 0.3).astype(np.float32)
    off2, method2, conf2, applied2, detail2 = audio_align.align_pair(ref, delayed)
    assert applied2 is True
    assert method2 == "gcc-phat"
    assert abs(off2 - 2.5) < 0.01
    assert conf2 >= audio_align.GCC_MIN_SNR
    assert detail2 is None


def test_align_pair_chroma_fallback_matches_different_timbre_melody() -> None:
    # Non-repeating 24-second melody (60 notes x 0.4s) in distinct pitch classes.
    rng = np.random.default_rng(7)
    seq = [(60 + int(rng.integers(0, 12)), 0.4) for _ in range(60)]
    ref = _melody_wave(seq, harmonic=0.0)
    # Clip is an octave higher (disjoint frequencies so GCC-PHAT cannot match) and starts 4.0s (10 notes) into ref.
    clip_body = _melody_wave([(m + 12, d) for m, d in seq[10:50]], harmonic=0.0)

    offset_s, method, conf, applied, detail = audio_align.align_pair(ref, clip_body)
    assert applied is True
    assert method == "chroma"
    assert abs(offset_s - 4.0) < 0.15
    assert conf >= audio_align.CHROMA_MIN_Z
    assert detail is None

    # Precomputed ref_chroma produces the exact same match.
    ref_chroma = audio_align.chroma_cens(ref)
    off_pre, method_pre, conf_pre, applied_pre, _ = audio_align.align_pair(ref, clip_body, ref_chroma=ref_chroma)
    assert (off_pre, method_pre, conf_pre, applied_pre) == (offset_s, method, conf, applied)


def test_align_pair_transcript_fallback_and_unchanged() -> None:
    ref = _rng_wave(10, 12.0)
    clip = _rng_wave(11, 12.0)
    # Uncorrelated noise with no transcripts -> unchanged.
    off0, method0, _, applied0, detail0 = audio_align.align_pair(ref, clip)
    assert (off0, method0, applied0) == (0.0, "unchanged", False)
    assert detail0 is not None

    # With matching lyric bigrams shifted by -2.5s -> transcript fallback locks to -2.5s.
    words = ["the", "quick", "brown", "fox", "jumps", "over", "a", "very", "lazy", "dog"]
    ref_segs = [
        {"start": 0.0, "end": 1.0, "doubtful": True, "words": [{"word": "ignored", "start": 0.1}]},
        {
            "start": 5.0,
            "end": 10.0,
            "doubtful": False,
            "words": [{"word": f"{w}!", "start": 5.0 + i * 0.5} for i, w in enumerate(words)],
        },
    ]
    clip_segs = [
        {
            "start": 7.5,
            "end": 12.5,
            "doubtful": False,
            "words": [{"word": w.upper(), "start": 7.5 + i * 0.5} for i, w in enumerate(words)],
        }
    ]
    offset_s, method, conf, applied, detail = audio_align.align_pair(
        ref, clip, ref_segments=ref_segs, clip_segments=clip_segs
    )
    assert applied is True
    assert method == "transcript"
    assert abs(offset_s - (-2.5)) < 0.05
    assert conf >= audio_align.TRANSCRIPT_MIN_MATCHES
    assert detail is None


def test_transcript_and_chroma_edge_cases() -> None:
    # Too few words or disjoint transcripts return (None, 0).
    assert audio_align._align_transcript([], []) == (None, 0)
    one_word = [{"words": [{"word": "hello", "start": 1.0}, {"word": "!!!", "start": 1.5}]}]
    assert audio_align._align_transcript(one_word, one_word) == (None, 0)
    a_segs = [{"words": [{"word": "alpha", "start": 1.0}, {"word": "beta", "start": 2.0}]}]
    b_segs = [{"words": [{"word": "gamma", "start": 1.0}, {"word": "delta", "start": 2.0}]}]
    assert audio_align._align_transcript(a_segs, b_segs) == (None, 0)

    # Short audio for GCC-PHAT and chroma returns empty / zero defaults, and 1-12 frame audio returns (12, T).
    tiny = np.zeros(100, dtype=np.float32)
    assert audio_align._gcc_phat(tiny, tiny) == (0.0, 0.0, 0.0)
    empty_chroma = audio_align.chroma_cens(tiny)
    assert empty_chroma.shape == (12, 0)
    assert audio_align._align_chroma(empty_chroma, empty_chroma) == (0.0, 0.0, 0.0)
    short_5 = np.zeros(4096 + 4 * audio_align.HOP, dtype=np.float32)
    assert audio_align.chroma_cens(short_5).shape == (12, 5)


def test_measure_sync_curve_detects_global_drift_and_sync_points() -> None:
    sr = audio_align.SR
    dur = 45.0
    t_all = np.arange(int(dur * sr), dtype=np.float32) / sr
    mod = (0.55 + 0.45 * np.sin(2 * np.pi * 1.1 * t_all)).astype(np.float32)
    ref = (_rng_wave(777, dur, sr=sr) * mod).astype(np.float32)
    # Resample ref to simulate a clip running 0.15% fast (+1500 ppm).
    t_clip = np.arange(int(dur * sr), dtype=np.float64) * 1.0015
    valid = t_clip < len(ref) - 1
    clip = np.interp(t_clip[valid], np.arange(len(ref), dtype=np.float64), ref).astype(np.float32)

    ic, speed, drift_ppm, sync_pts = audio_align.measure_sync_curve(ref, clip, sr=sr)
    assert abs(ic) < 0.05
    assert 1000.0 <= drift_ppm <= 2000.0
    assert 0.997 <= speed <= 0.9995
    assert len(sync_pts) >= 5


def test_measure_sync_curve_no_drift_short_silent_and_envelope_fallback() -> None:
    sr = audio_align.SR
    dur = 35.0
    ref = _rng_wave(888, dur, sr=sr)

    # No drift with small constant +40 ms shift -> speed stays 1.0, intercept refines +0.04s.
    shift = int(0.04 * sr)
    shifted = np.zeros_like(ref)
    shifted[:-shift] = ref[shift:]
    ic, speed, drift_ppm, sync_pts = audio_align.measure_sync_curve(ref, shifted, sr=sr)
    assert speed == 1.0
    assert abs(drift_ppm) < 100.0
    assert abs(ic - 0.04) < 0.01
    assert len(sync_pts) >= 5

    # Short clips return no-op defaults.
    assert audio_align.measure_sync_curve(ref[: sr * 5], ref[: sr * 5], sr=sr) == (0.0, 1.0, 0.0, [])

    # Silent / uncorrelated clips (< 3 matched windows) return no-op defaults.
    zeros = np.zeros(int(20.0 * sr), dtype=np.float32)
    ic_z, spd_z, ppm_z, pts_z = audio_align.measure_sync_curve(zeros, zeros, sr=sr)
    assert (ic_z, spd_z, ppm_z) == (0.0, 1.0, 0.0)
    assert len(pts_z) < 3

    # Envelope-lag fallback inside measure_sync_curve: same amplitude envelope on independent noise carriers
    # (uncorrelated waveforms -> GCC-PHAT < 7.0, identical envelopes -> _env_lag_local locks to +80 ms).
    t_env = np.arange(int(20.0 * sr), dtype=np.float32) / sr
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * t_env) * np.cos(2 * np.pi * 0.37 * t_env)).astype(np.float32)
    a_env = (env * _rng_wave(901, 20.0, sr=sr)).astype(np.float32)
    b_env_raw = (env * _rng_wave(902, 20.0, sr=sr)).astype(np.float32)
    lag_s = int(0.08 * sr)
    b_env = np.zeros_like(b_env_raw)
    b_env[:-lag_s] = b_env_raw[lag_s:]
    ic_e, spd_e, _, pts_e = audio_align.measure_sync_curve(a_env, b_env, sr=sr)
    assert spd_e == 1.0
    assert abs(ic_e - 0.08) < 0.03
    assert len(pts_e) >= 3

    # Direct _env_lag_local checks (short input + known lag).
    assert audio_align._env_lag_local(ref[:100], ref[:100], sr=sr) == (0.0, 0.0)
    e_off, corr = audio_align._env_lag_local(a_env[: sr * 6], b_env[: sr * 6], sr=sr)
    assert corr > 0.7
    assert abs(e_off - 0.08) < 0.03


def test_decode_mono_ffmpeg_invocation(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_ffmpeg(args: list[str], **_k: object) -> bytes:
        calls.append(list(args))
        return np.array([0.25, -0.5], dtype=np.float32).tobytes()

    monkeypatch.setattr(media, "ffmpeg", fake_ffmpeg)

    pcm = audio_align.decode_mono(Path("/tmp/sample.mp4"), start=2.0, duration=10.0)
    assert pcm.shape == (2,)
    assert np.allclose(pcm, [0.25, -0.5])
    assert "-ss" in calls[-1]
    assert "-t" in calls[-1]
    assert "10.0000" in calls[-1]

    # Duration exceeding max_duration is capped to max_duration.
    audio_align.decode_mono("/tmp/long.mp4", duration=900.0, max_duration=120.0)
    assert "-ss" not in calls[-1]
    assert "120.0000" in calls[-1]

    # No duration and no max_duration omits -t.
    audio_align.decode_mono("/tmp/raw.mp4", duration=None, max_duration=None)
    assert "-t" not in calls[-1]
