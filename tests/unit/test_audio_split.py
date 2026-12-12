"""Unit tests for `strata_python.audio_split` (STFT Wiener subtraction, exact clean+bleed split, decode_stereo, encode_flac)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from strata_python import audio_split, media


def _modulated_tone(sr: int, dur: float, freqs: list[float], mod_hz: float, seed: int) -> NDArray[np.float32]:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    env = (0.55 + 0.45 * np.sin(2 * np.pi * mod_hz * t + seed)).astype(np.float32)
    sig = sum(np.sin(2 * np.pi * f * t + seed * 0.7) for f in freqs) / max(1, len(freqs))
    return (env * sig).astype(np.float32)


def test_stft_istft_and_frame_helpers() -> None:
    tiny = np.zeros(100, dtype=np.float32)
    assert audio_split._stft(tiny, 512, 128).shape == (0, 257)

    sr = 16000
    sig = _modulated_tone(sr, 1.0, [440.0, 880.0], mod_hz=2.0, seed=3)
    spec = audio_split._stft(sig, 512, 128)
    recon = audio_split._istft(spec, len(sig), 512, 128)
    # Interior (away from first/last window edge) reconstructs faithfully.
    assert np.allclose(recon[512:-512], sig[512:-512], atol=1e-4)

    arr = np.arange(20, dtype=np.float32).reshape(10, 2)
    assert audio_split._shift_frames(arr, 0) is arr
    pos = audio_split._shift_frames(arr, 2)
    assert np.all(pos[:2] == 0.0)
    assert np.array_equal(pos[2:], arr[:-2])
    neg = audio_split._shift_frames(arr, -2)
    assert np.all(neg[-2:] == 0.0)
    assert np.array_equal(neg[:-2], arr[2:])


def test_subtract_and_split_reference_mono_stereo_lags_and_sync_points() -> None:
    sr = 16000
    ref = _modulated_tone(sr, 4.0, [300.0, 600.0, 1200.0], mod_hz=1.7, seed=1)
    voice = _modulated_tone(sr, 4.0, [2600.0, 3200.0], mod_hz=2.9, seed=7)

    # Shift ref by +32 ms to exercise positive fine-lag alignment; mix bleed + foreground voice.
    shift = int(0.032 * sr)
    bleed = np.zeros_like(ref)
    bleed[shift:] = 0.5 * ref[:-shift]
    mic = (bleed + 0.3 * voice).astype(np.float32)

    # strength=0 (and negative clamped to 0) is a no-op.
    same, b0 = audio_split.subtract_reference(mic, ref, strength=0.0, sr=sr, n_fft=512, hop=128)
    assert b0 == 0.0
    assert np.allclose(same, mic)
    same_neg, b_neg = audio_split.subtract_reference(mic, ref, strength=-0.5, sr=sr, n_fft=512, hop=128)
    assert b_neg == 0.0
    assert np.allclose(same_neg, mic)

    # Short input (< n_fft) and too-few-frames input (< 4 STFT frames) are safe no-ops.
    tiny = np.zeros(100, dtype=np.float32)
    out_tiny, bt = audio_split.subtract_reference(tiny, tiny, strength=1.0, sr=sr, n_fft=512, hop=128)
    assert bt == 0.0
    assert out_tiny.shape == (100,)
    short = np.zeros(600, dtype=np.float32)
    _, bs = audio_split.subtract_reference(short, short, strength=1.0, sr=sr, n_fft=512, hop=128)
    assert bs == 0.0

    # Full subtraction reduces bleed substantially and split_reference is an exact additive decomposition.
    cleaned, bleed_part, bleed_frac = audio_split.split_reference(mic, ref, sr=sr, n_fft=512, hop=128)
    assert bleed_frac > 0.15
    assert float(np.sqrt(np.mean(cleaned**2))) < float(np.sqrt(np.mean(mic**2))) * 0.85
    assert np.allclose(cleaned + bleed_part, mic, atol=1e-5)

    # Stereo (2, N) input, stereo reference, negative fine-lag (-32 ms), and piecewise sync_points.
    bleed_neg = np.zeros_like(ref)
    bleed_neg[:-shift] = 0.5 * ref[shift:]
    stereo_mic = np.stack([bleed_neg + 0.2 * voice, bleed_neg * 0.8 + 0.2 * voice], axis=0).astype(np.float32)
    stereo_ref = np.stack([ref, ref * 0.9], axis=0).astype(np.float32)

    clean_st, bleed_st, frac_st = audio_split.split_reference(stereo_mic, stereo_ref, sr=sr, n_fft=512, hop=128)
    assert clean_st.shape == stereo_mic.shape
    assert bleed_st.shape == stereo_mic.shape
    assert frac_st > 0.1
    assert np.allclose(clean_st + bleed_st, stereo_mic, atol=1e-5)

    clean_sp, bleed_sp, frac_sp = audio_split.split_reference(
        stereo_mic, ref, sr=sr, n_fft=512, hop=128, sync_points=[[0.0, 0.032], [4.0, 0.032]]
    )
    assert clean_sp.shape == stereo_mic.shape
    assert frac_sp > 0.1
    assert np.allclose(clean_sp + bleed_sp, stereo_mic, atol=1e-5)


def test_decode_stereo_and_encode_flac_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_decode(args: list[str], **_k: object) -> bytes:
        calls.append(list(args))
        return np.array([0.1, -0.1, 0.2, -0.2], dtype=np.float32).tobytes()

    monkeypatch.setattr(media, "ffmpeg", fake_decode)

    pcm = audio_split.decode_stereo(Path("/tmp/a.mp4"), start=1.5, duration=2.0, speed=0.998)
    assert pcm.shape == (2, 2)
    assert np.allclose(pcm[0], [0.1, 0.2])
    assert np.allclose(pcm[1], [-0.1, -0.2])
    assert "-ss" in calls[-1]
    assert "atempo=0.998000" in calls[-1]

    # Default start=0.0 and speed=1.0 omit -ss and -af.
    audio_split.decode_stereo("/tmp/b.mp4", duration=1.0)
    assert "-ss" not in calls[-1]
    assert "-af" not in calls[-1]

    # Empty output returns (2, 0).
    monkeypatch.setattr(media, "ffmpeg", lambda *_a, **_k: b"")
    assert audio_split.decode_stereo("/tmp/empty.mp4", start=0.0, duration=1.0).shape == (2, 0)

    # Mono input to encode_flac is rejected with ValueError.
    with pytest.raises(ValueError, match="stereo"):
        audio_split.encode_flac(np.zeros(10, dtype=np.float32), tmp_path / "mono.flac")

    def fake_encode(args: list[str], *, input: bytes | None = None, **_k: object) -> bytes:
        assert input is not None
        assert len(input) > 0
        with open(args[-1], "wb") as f:
            f.write(b"fLaC-mock")
        return b""

    monkeypatch.setattr(media, "ffmpeg", fake_encode)
    dest = tmp_path / "sub" / "out.flac"
    audio_split.encode_flac(pcm, dest)
    assert dest.read_bytes() == b"fLaC-mock"

    # Relative filename with no parent directory also succeeds.
    monkeypatch.chdir(tmp_path)
    audio_split.encode_flac(pcm, "relative.flac")
    assert (tmp_path / "relative.flac").read_bytes() == b"fLaC-mock"

    # Failure cleans up temporary file and re-raises MediaError.
    def fail_encode(args: list[str], **_k: object) -> bytes:
        with open(args[-1], "wb") as f:
            f.write(b"partial")
        raise media.MediaError("ffmpeg failed")

    monkeypatch.setattr(media, "ffmpeg", fail_encode)
    with pytest.raises(media.MediaError):
        audio_split.encode_flac(pcm, tmp_path / "sub" / "fail.flac")
    assert not list((tmp_path / "sub").glob("*.tmp.*.flac"))
