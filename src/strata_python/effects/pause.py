"""A paused VHS tape: the picture stops on one frame (or one field of it), shakes between two fields, wears a blocky
"PAUSE" sign and a noise band crawling up the frame, and the tape's own faults come and go over it.

Why it is built as it is:

- **A source, not a pass-through.** The item holds the edit's frame at its start for the whole of its stretch, whatever is
  under it (other clips, a gap of black, nothing). So it works on the joined edit (`Output.effects`) where the stretch may
  run past the last clip, as well as on one `Cut`. ffmpeg's `freezeframes` does the hold; frames outside the stretch are
  the input's own, bit for bit, as for every effect here.
- **Reuse, not a copy of VHS.** The tape damage under the pause is `vhs.schedule` with a preset for a stopped tape (no
  rolls, light tears, snow, dropouts, colour drift, jitter) and one `intensity`; `vhs.video_filters` paints it. The pause's
  own parts are events too (`hold`, `flip`, `sign`, `thump`) so sound and an editor's lane read the same schedule.
- **The sign is drawn with boxes.** A 5x7 block font becomes rows of `drawbox` runs, so the sign is crisp, chunky and
  needs no font file, no image and no library; its size, colour, corner, blink and delay are settings.
- **Sound.** A VCR on pause is silent but for hiss: the footage's own sound is muted (or ducked) for the stretch and a
  generated stem of hiss, the tape's fault sounds and a thump at the start is mixed in. Both are settings.
"""

from __future__ import annotations

import array
import dataclasses
import math
import os
import tempfile
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects import sound, vhs
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

NAME = "pause"
VERSION = 1
KINDS = ("hold", "flip", "sign", "thump")

# A 5x7 block font: each glyph is seven rows of five columns ("#" lit).
_FONT: dict[str, tuple[str, ...]] = {
    " ": ("     ",) * 7,
    "A": (" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"),
    "B": ("#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "),
    "C": (" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "),
    "D": ("#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "),
    "E": ("#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"),
    "F": ("#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "),
    "G": (" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"),
    "H": ("#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"),
    "I": (" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "J": ("  ###", "   # ", "   # ", "   # ", "   # ", "#  # ", " ##  "),
    "K": ("#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"),
    "L": ("#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"),
    "M": ("#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"),
    "N": ("#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"),
    "O": (" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "P": ("#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "),
    "Q": (" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"),
    "R": ("#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"),
    "S": (" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "),
    "T": ("#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "),
    "U": ("#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "V": ("#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "),
    "W": ("#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"),
    "X": ("#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"),
    "Y": ("#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "),
    "Z": ("#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"),
    "0": (" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "),
    "2": (" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"),
    "3": ("#### ", "    #", "    #", " ### ", "    #", "    #", "#### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": (" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", "  #  ", "  #  ", "  #  "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "),
    "-": ("     ", "     ", "     ", "#####", "     ", "     ", "     "),
    ".": ("     ", "     ", "     ", "     ", "     ", " ##  ", " ##  "),
    ":": ("     ", " ##  ", " ##  ", "     ", " ##  ", " ##  ", "     "),
    ">": ("#    ", "##   ", "###  ", "#### ", "###  ", "##   ", "#    "),
    "|": (" ##  ", " ##  ", " ##  ", " ##  ", " ##  ", " ##  ", " ##  "),
    "!": ("  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "     ", "  #  "),
}
_BARS = ("## ##", "## ##", "## ##", "## ##", "## ##", "## ##", "## ##")  # the two bars of the pause symbol
_COLOURS = {"white": "0xf0f0f0", "green": "0x40ff70", "red": "0xff4040", "amber": "0xffb020", "cyan": "0x40e8ff"}


@dataclass(frozen=True, kw_only=True)
class PauseParams(Params):
    # --- the held picture
    hold_offset: int = param(
        0,
        "Hold frame",
        min=0,
        max=60,
        unit="frames",
        help="Which frame to hold: 0 is the frame under the start",
        group="Hold",
    )
    fields: str = param(
        "one",
        "Fields",
        choices=("one", "two"),
        help="one: a single field line-doubled, softer, as a VCR shows a paused frame; two: the whole frame",
        group="Hold",
    )
    judder: float = param(
        3.0,
        "Judder",
        min=0,
        max=12,
        step=0.5,
        unit="Hz",
        help="How often the picture flips between its two fields",
        group="Hold",
    )
    bounce: int = param(
        2, "Bounce", min=1, max=8, unit="lines", help="How far the picture steps between the fields", group="Hold"
    )
    # --- the sign
    sign_style: str = param(
        "text",
        "Sign",
        choices=("text", "bars", "none"),
        help="text: the bars and a word; bars: the bars alone",
        group="Sign",
    )
    sign_text: str = param("PAUSE", "Sign word", help="Capitals, digits and - . : > | !", group="Sign")
    sign_colour: str = param("green", "Sign colour", choices=tuple(_COLOURS), group="Sign")
    sign_corner: str = param(
        "top-left", "Sign corner", choices=("top-left", "top-right", "bottom-left", "bottom-right"), group="Sign"
    )
    sign_size: int = param(
        0,
        "Block size",
        min=0,
        max=24,
        unit="px",
        help="Size of one block of the font in output pixels; 0 fits the picture",
        group="Sign",
    )
    sign_delay: float = param(0.0, "Appears after", min=0, max=10, step=0.1, unit="s", group="Sign")
    sign_blink: float = param(1.0, "Blink", min=0, max=4, step=0.1, unit="Hz", help="0 keeps it on", group="Sign")
    sign_duty: float = param(
        0.7, "Blink on-time", min=0.1, max=1, step=0.05, help="Share of each blink it shows", group="Sign"
    )
    # --- the noise band
    band: float = param(0.5, "Noise band", min=0, max=1, step=0.05, help="How strong; 0 for none", group="Band")
    band_height: float = param(
        0.12, "Band height", min=0.02, max=0.4, step=0.01, help="Share of the picture's height", group="Band"
    )
    band_speed: float = param(0.12, "Band speed", min=0, max=1, step=0.01, unit="pictures/s", group="Band")
    band_direction: str = param("up", "Band direction", choices=("up", "down"), group="Band")
    # --- the tape under it
    intensity: float = param(
        0.35, "Tape damage", min=0, max=1, step=0.05, help="The VHS effect's one control", group="Tape"
    )
    faults: float = param(0.8, "Faults a second", min=0, max=10, step=0.05, unit="/s", group="Tape")
    # --- sound
    audio_mode: str = param(
        "mute",
        "Footage sound",
        choices=("mute", "duck", "keep"),
        help="What happens to the sound under the pause",
        group="Sound",
    )
    duck_db: float = param(-24.0, "Duck by", min=-60, max=0, step=1, unit="dB", group="Sound")
    hiss: float = param(0.3, "Hiss", min=0, max=1, step=0.05, help="Steady tape hiss; 0 for none", group="Sound")
    hiss_db: float = param(-18.0, "Sound level", min=-60, max=6, step=1, unit="dB", group="Sound")
    thump: bool = param(True, "Thump at the start", group="Sound")

    def __post_init__(self) -> None:
        super().__post_init__()
        bad = sorted({c for c in self.sign_text.upper() if c not in _FONT})
        if bad:
            raise ValueError(
                f"Sign word ({'sign_text'}) cannot show {' '.join(bad)}: use capitals, digits and - . : > | !"
            )


def _vhs(p: PauseParams) -> vhs.VhsParams:
    """The tape under a pause: a stopped tape does not roll, stutter or tear much; it snows, drops out, drifts and shakes."""
    return vhs.VhsParams(
        intensity=p.intensity, rate=p.faults, margin=0.0, roll_weight=0.0, stutter_weight=0.0, tear_weight=0.4,
        static_weight=1.0, dropout_weight=1.0, colour_weight=1.0, jitter_weight=1.0, crease_weight=0.5,
        audio=True, audio_gain_db=p.hiss_db, hiss=p.hiss, audio_follow=False,
        # the tape's constant wear grows with the one intensity setting, and is none at 0 (frames then stay the input's)
        chroma_shift=round(10 * p.intensity, 1), softness=round(2 * p.intensity, 1), noise=round(16 * p.intensity),
        headswitch=round(30 * p.intensity), tracking=round(80 * p.intensity / 2) * 2,
        # the screen look (detail, smear, scan lines) grows the same way and is none at 0; a held frame has no motion to comb, and the
        # pause's own flips are its field structure, so no interlacing or field jitter
        detail=round(1 - 0.4 * p.intensity, 2), chroma_smear=round(3 * p.intensity, 1), scanlines=round(0.22 * p.intensity, 2),
        interlace=0.0, field_jitter=0.0,
    )  # fmt: skip


def _vhs_view(s: Schedule) -> Schedule:
    """`s` as the VHS schedule it embeds, for VHS's own painters."""
    p = PauseParams.from_json(s.params)
    own = set(KINDS)
    return dataclasses.replace(
        s,
        effect=vhs.NAME,
        version=vhs.VERSION,
        params=_vhs(p).to_json(),
        events=tuple(e for e in s.events if e.kind not in own),
    )


def _snap_span(rate: mediatime.Rate, a: Fraction, b: Fraction) -> tuple[Fraction, Fraction]:
    a = rate.snap(a)
    return a, max(a + rate.frame_s, rate.snap(b))


def schedule(params: PauseParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """Place the hold, the field flips, the sign's appearance and the tape faults over `[0, duration)`. Deterministic."""
    p = params
    base = vhs.schedule(_vhs(p), seed, duration, rate)
    events = list(base.events)
    count = len(mediatime.Span(Fraction(0), duration).frames(rate))
    events.append(Event("hold", Fraction(0), Fraction(0), 1.0, {"frame": min(p.hold_offset, count - 1)}))
    if p.judder > 0:
        half = Fraction(1) / mediatime.rational(max(round(p.judder * 2, 4), 0.0001))  # a tiny rate is not zero
        k = 0
        while (k * 2 + 1) * half < duration:
            lo, hi = _snap_span(rate, (2 * k + 1) * half, (2 * k + 2) * half)
            if lo >= duration:
                break
            events.append(Event("flip", lo, min(hi, duration), 1.0, {"lines": p.bounce}))
            k += 1
    if p.sign_style != "none":
        start = rate.snap(mediatime.rational(round(p.sign_delay, 4)))
        if start < duration:
            if p.sign_blink > 0:
                period = Fraction(1) / mediatime.rational(max(round(p.sign_blink, 4), 0.0001))
                on = period * mediatime.rational(round(p.sign_duty, 4))
                t = start
                while t < duration:
                    lo, hi = _snap_span(rate, t, t + on)
                    if lo >= duration:  # snapping moved the start to or past the end
                        break
                    events.append(Event("sign", lo, min(hi, duration), 1.0, {"text": _sign_text(p)}))
                    t += period
            else:
                events.append(Event("sign", start, duration, 1.0, {"text": _sign_text(p)}))
    if p.thump:
        events.append(Event("thump", Fraction(0), min(duration, rate.frame_s * 3), 1.0, {}))
    events.sort(key=lambda e: (e.start, e.end, e.kind))
    return Schedule(NAME, VERSION, seed, rate, duration, p.to_json(), tuple(events), base.curves)


def _sign_text(p: PauseParams) -> str:
    return p.sign_text.upper() if p.sign_style == "text" else ""


def _glyph_boxes(p: PauseParams, text: str, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The sign as rectangles `(x, y, w, h)` in output pixels: the bars, then the word, a block per lit font pixel merged along rows."""
    cell = p.sign_size or max(2, round(height / 80))
    glyphs = [_BARS] + ([_FONT[c] for c in text] if text else [])
    cols = sum(6 for _ in glyphs) - 1
    w, h = cols * cell, 7 * cell
    margin = max(cell * 2, round(min(width, height) * 0.06)) // 2 * 2
    x0 = margin if p.sign_corner.endswith("left") else width - margin - w
    y0 = margin if p.sign_corner.startswith("top") else height - margin - h
    x0, y0 = max(0, x0) // 2 * 2, max(0, y0) // 2 * 2
    boxes: list[tuple[int, int, int, int]] = []
    for row in range(7):
        run: int | None = None
        col = 0
        line = ""
        for g in glyphs:
            line += g[row] + " "
        line = line[:-1]
        for col, ch in enumerate(line + " "):
            if ch == "#" and run is None:
                run = col
            elif ch != "#" and run is not None:
                boxes.append((x0 + run * cell, y0 + row * cell, (col - run) * cell, cell))
                run = None
    return boxes


def _tag(s: Schedule, workdir: str) -> str:
    """A name for this use: filter labels must differ even for two identical items (a marker file reserves it)."""
    import hashlib
    import json

    h = hashlib.sha256(json.dumps(s.to_json(), sort_keys=True).encode()).hexdigest()[:8]
    n = 0
    while os.path.exists(os.path.join(workdir, f"pause-{h}-{n}.tag")):
        n += 1
    open(os.path.join(workdir, f"pause-{h}-{n}.tag"), "w").close()
    return f"{h}x{n}"


def video_filters(s: Schedule, width: int, height: int, workdir: str) -> list[str]:
    """The ffmpeg chain for `s` (with side branches, to be joined with commas): hold, field flips, sign, band, then the tape."""
    p = PauseParams.from_json(s.params)
    tag = _tag(s, workdir)
    rate = s.rate
    first = len(mediatime.Span(Fraction(0), s.origin).frames(rate)) if s.origin else 0
    frames = len(mediatime.Span(Fraction(0), s.origin + s.duration).frames(rate)) - first
    if frames < 1:
        return []
    hold = min(first + p.hold_offset, first + frames - 1)
    chain: list[str] = []

    def lab(name: str) -> str:
        return f"[{name}{tag}]"

    chain.append(
        f"split{lab('fa')}{lab('fb')};{lab('fa')}{lab('fb')}freezeframes=first={first}:last={first + frames - 1}:replace={hold}"
    )
    span = vhs._union([(s.origin, s.origin + s.duration)])  # pyright: ignore[reportPrivateUsage]
    flips = [(e.start, e.end) for e in s.events if e.kind == "flip"]
    one = f"scale=w={width}:h={height // 2}:flags=neighbor,scale=w={width}:h={height}:flags=neighbor"
    if p.fields == "one":  # the held field, line-doubled, for the whole stretch
        chain.append(
            f"split{lab('ma')}{lab('xa')};{lab('xa')}{one}{lab('ya')};{lab('ma')}{lab('ya')}overlay=enable='{span}'"
        )
    if flips:
        shift = max(1, p.bounce)
        down = f"crop=w=iw:h=ih-{shift}:x=0:y={shift},pad=w=iw:h=ih:x=0:y=0,fillborders=bottom={shift}:mode=smear"
        other = f"{down},{one}" if p.fields == "one" else down
        chain.append(
            f"split{lab('mb')}{lab('xb')};{lab('xb')}{other}{lab('yb')};{lab('mb')}{lab('yb')}"
            f"overlay=enable='{vhs._union(flips)}'"  # pyright: ignore[reportPrivateUsage]
        )
    signs = [(e.start, e.end) for e in s.events if e.kind == "sign"]
    if signs:
        text = next(e.attrs["text"] for e in s.events if e.kind == "sign")
        boxes = _glyph_boxes(p, text, width, height)
        cell = p.sign_size or max(2, round(height / 80))
        gate = vhs._union(signs)  # pyright: ignore[reportPrivateUsage]
        shadow = [
            f"drawbox=x={x + cell}:y={y + cell}:w={w}:h={h}:color=black@0.75:t=fill:enable='{gate}'"
            for x, y, w, h in boxes
        ]
        lit = [
            f"drawbox=x={x}:y={y}:w={w}:h={h}:color={_COLOURS[p.sign_colour]}:t=fill:enable='{gate}'"
            for x, y, w, h in boxes
        ]
        chain += [*shadow, *lit]
    if p.band > 0:
        bh = max(8, round(height * p.band_height)) // 2 * 2
        travel = height - bh
        t0 = f"{float(s.origin):.6f}"
        run = f"mod({p.band_speed * height:.4f}*(t-{t0}),{travel})"
        y = f"2*floor(({run if p.band_direction == 'down' else f'{travel}-{run}'})/2)"
        wobble = f"2*floor((5*sin(t*53)+3*sin(t*17+{s.seed % 97}))/2)"
        strength = round(15 + 90 * p.band)
        chain.append(
            f"split{lab('mc')}{lab('xc')};{lab('xc')}crop=w=iw:h={bh}:x=0:y='{y}',"
            f"noise=alls={strength}:allf=t+u:all_seed={s.seed % 2**31},eq=contrast={1 + 0.4 * p.band:.2f}:saturation=0.5{lab('yc')};"
            f"{lab('mc')}{lab('yc')}overlay=x='{wobble}':y='{y}':enable='{span}'"
        )
    chain += vhs.video_filters(_vhs_view(s), width, height, workdir)
    return chain


def has_sound(s: Schedule) -> bool:
    p = PauseParams.from_json(s.params)
    return p.hiss > 0 or p.thump or p.audio_mode != "keep" or vhs.has_sound(_vhs_view(s))


def audio_filters(s: Schedule, workdir: str) -> list[str]:
    """What happens to the footage's own sound: muted or ducked for the stretch, then the tape's warble."""
    p = PauseParams.from_json(s.params)
    out: list[str] = []
    if p.audio_mode != "keep":
        gain = 0.0 if p.audio_mode == "mute" else 10 ** (p.duck_db / 20)
        a, b = float(s.origin), float(s.origin + s.duration)
        out.append(f"volume=volume='if(between(t,{a:.6f},{b:.6f}),{gain:.5f},1)':eval=frame")
    return out + vhs.audio_filters(_vhs_view(s), workdir)


def audio_wav(s: Schedule, path: str, sample_rate: int = 48000, level_db: float = 0.0) -> bool:
    """The generated sound: steady hiss, the tape's fault sounds and a thump at the start, silent before the stretch."""
    p = PauseParams.from_json(s.params)
    if not has_sound(s):
        return False
    n = round((s.origin + s.duration) * sample_rate)
    first = round(s.origin * sample_rate)
    mixed = array.array("f", bytes(4 * n))
    if p.hiss > 0:
        sound.hiss_into(mixed, first, n, p.hiss, 0.6, s.seed, sample_rate)
    if p.thump:
        for k in range(min(n - first, round(0.12 * sample_rate))):
            tt = k / sample_rate
            mixed[first + k] += 0.7 * math.sin(2 * math.pi * 60 * tt) * math.exp(-tt * 35)
    gain = 10 ** ((p.hiss_db + level_db) / 20) * 32767
    inner = _vhs_view(s)
    if vhs.has_sound(inner):
        with tempfile.TemporaryDirectory() as d:
            tmp = os.path.join(d, "v.wav")
            if vhs.audio_wav(inner, tmp, sample_rate, level_db):
                with wave.open(tmp, "rb") as w:
                    data = array.array("h", w.readframes(w.getnframes()))
                for i, v in enumerate(data[:n]):
                    mixed[i] += v / max(
                        gain, 1e-9
                    )  # the embedded stem is already at `hiss_db`: cancel the final gain so it is applied once
    pcm = array.array("h", (max(-32767, min(32767, round(v * gain))) for v in mixed))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return True


def describe() -> dict[str, Any]:
    return {
        "name": NAME,
        "version": VERSION,
        "kinds": [*KINDS, *vhs.KINDS],
        "schema": [f.to_json() for f in PauseParams.schema()],
    }
