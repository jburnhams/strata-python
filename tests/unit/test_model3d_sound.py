import io
import struct
import wave

import numpy as np
import pytest
from test_model3d_export import still

from strata_python.model3d import sound
from strata_python.model3d.export import Options, export


def float_wav(samples: np.ndarray, rate: int = 44100, channels: int = 1) -> bytes:
    raw = samples.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * channels * 4, channels * 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    return b"RIFF" + struct.pack("<I", len(body)) + body


def tone(hz: float, rate: int = 44100) -> np.ndarray:
    return 0.5 * np.sin(2 * np.pi * hz * np.arange(rate) / rate)


def opened(data: bytes) -> tuple[tuple[int, int, int], np.ndarray]:
    with wave.open(io.BytesIO(data)) as w:
        return (w.getnchannels(), w.getsampwidth(), w.getframerate()), np.frombuffer(
            w.readframes(w.getnframes()), "<i2"
        )


def test_a_float_master_becomes_the_wav_the_game_loads():
    both = np.repeat(tone(440), 2)
    form, pcm = opened(sound.to_game(float_wav(both, channels=2)))
    assert form == (1, 2, 22050)
    assert len(pcm) == 22050
    expected = tone(440, 22050) * 32767
    assert np.abs(pcm[100:-100] - expected[100:-100]).max() < 200


def test_what_the_lower_rate_cannot_hold_is_filtered_out_and_not_folded_back():
    _, pcm = opened(sound.to_game(float_wav(tone(15000))))
    assert np.abs(pcm[100:-100]).max() < 1000


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_whole_number_samples_of_each_width_are_read(width: int):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(22050)
        top = bytes([255]) if width == 1 else b"\xff" * (width - 1) + b"\x7f"
        w.writeframes(top * 10)
    samples, rate = sound.read(out.getvalue())
    assert rate == 22050
    assert samples == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (b"ID3 an mp3", "not a WAV"),
        (b"RIFF\0\0\0\0WAVE", "does not say"),
        (float_wav(np.zeros(0)), "empty"),
        (float_wav(np.zeros(32 * 8000), rate=8000), "longer"),
        (float_wav(np.zeros(4), rate=1), "cannot be read"),
    ],
)
def test_a_sound_that_cannot_be_used_says_why(data: bytes, why: str):
    with pytest.raises(ValueError, match=why):
        sound.to_game(data)


def test_a_player_gets_every_name_the_game_asks_for_and_says_what_it_left_out():
    takes = [float_wav(tone(200)[:100]), float_wav(tone(300)[:100])]
    out = export(still(), "md2", Options(name="cow", kind="player", sounds={"death": takes, "attack": takes}))
    wavs = sorted(p for p in out.files if p.endswith(".wav"))
    assert wavs == [f"players/cow/death{i}.wav" for i in range(1, 5)]
    assert out.files[wavs[0]] == out.files[wavs[2]] != out.files[wavs[1]]
    assert any("attack" in n for n in out.notes)


def test_other_models_keep_their_sounds_by_action():
    out = export(still(), "md2", Options(name="cow", sounds={"idle": [float_wav(tone(200)[:100])], "pain": []}))
    assert [p for p in out.files if p.endswith(".wav")] == ["sound/cow/idle1.wav"]


def test_an_action_that_is_not_one_is_refused():
    with pytest.raises(ValueError, match="no action"):
        export(still(), "md2", Options(name="cow", sounds={"moo": [b""]}))
