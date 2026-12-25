"""A sound as Quake 2 loads it: mono 16-bit PCM WAV at 22050 Hz.

The engine takes only uncompressed mono WAV of 8 or 16 bits and resamples by dropping or repeating samples, so the
conversion is done here with a filter. The masters are read by hand because sound generators write 32-bit float WAV,
which `wave` refuses."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import io
import struct
import wave

import numpy as np
from numpy.typing import NDArray

RATE = 22050
TAPS = 16  # sinc lobes each side of a sample
MAX_SECONDS = 30.0  # a game sound is a few seconds; this bounds what one upload can cost
_PCM, _FLOAT, _EXTENSIBLE = 1, 3, 0xFFFE

Samples = NDArray[np.float64]


def _chunks(data: bytes) -> dict[bytes, bytes]:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("The sound is not a WAV file.")
    found: dict[bytes, bytes] = {}
    at = 12
    while at + 8 <= len(data):
        name, size = data[at : at + 4], struct.unpack_from("<I", data, at + 4)[0]
        found.setdefault(name, data[at + 8 : at + 8 + size])
        at += 8 + size + size % 2
    return found


def read(data: bytes) -> tuple[Samples, int]:
    """The samples mixed to one channel, from -1 to 1, and their rate. ValueError says what is wrong with the file."""
    chunks = _chunks(data)
    header, raw = chunks.get(b"fmt ", b""), chunks.get(b"data", b"")
    if len(header) < 16:
        raise ValueError("The WAV file does not say what it holds.")
    kind, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", header)
    if kind == _EXTENSIBLE and len(header) >= 26:
        kind = struct.unpack_from("<H", header, 24)[0]
    if not channels or not 1000 <= rate <= 384000:
        raise ValueError(f"The WAV file says {channels} channels at {rate} Hz, which cannot be read.")
    if (kind, bits) not in ((_PCM, 8), (_PCM, 16), (_PCM, 24), (_PCM, 32), (_FLOAT, 32)):
        raise ValueError(f"The WAV file holds {bits}-bit samples of a kind that cannot be read (format {kind}).")
    width = bits // 8
    count = len(raw) // (width * channels) * channels
    if not count:
        raise ValueError("The sound is empty.")
    if count / channels / rate > MAX_SECONDS:
        raise ValueError(f"The sound is longer than {MAX_SECONDS:g} seconds.")
    raw = raw[: count * width]
    samples: Samples
    if kind == _FLOAT:
        samples = np.nan_to_num(np.frombuffer(raw, "<f4").astype(np.float64))
    elif bits == 8:  # the one unsigned width
        samples = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    else:
        wide = np.zeros((count, 4), np.uint8)
        wide[:, 4 - width :] = np.frombuffer(raw, np.uint8).reshape(count, width)
        samples = wide.view("<i4")[:, 0].astype(np.float64) / 2**31
    return samples.reshape(-1, channels).mean(axis=1), rate


def resample(samples: Samples, rate: int, to: int = RATE) -> Samples:
    """At another rate, through a windowed sinc that removes what the lower rate cannot hold."""
    if rate == to:
        return samples
    cutoff = min(1.0, to / rate)
    half = int(np.ceil(TAPS / cutoff))
    out = np.empty(max(1, round(len(samples) * to / rate)))
    padded = np.pad(samples, (half, half + 1))
    offsets = np.arange(-half + 1, half + 1)
    for start in range(0, len(out), 4096):  # in pieces, so memory does not grow with the length
        at = np.arange(start, min(start + 4096, len(out))) * rate / to
        base = np.floor(at).astype(np.int64)
        away = offsets[None, :] - (at - base)[:, None]
        weights = cutoff * np.sinc(cutoff * away) * (0.5 + 0.5 * np.cos(np.pi * np.clip(away / half, -1, 1)))
        out[start : start + len(at)] = (padded[base[:, None] + offsets + half] * weights).sum(axis=1)
    return out


def to_game(data: bytes) -> bytes:
    """A WAV master as the WAV the game loads."""
    samples, rate = read(data)
    pcm = np.clip(np.round(resample(samples, rate) * 32767), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return out.getvalue()
