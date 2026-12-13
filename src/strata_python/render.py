"""An edit rendered to one file: stretches of source files cut on their frames and joined with no gap, by one ffmpeg run.
Beside `derive` (files made to show footage) on the same ffmpeg (`media.ffmpeg`, `MediaError`).

    cuts = [Cut("tape.mkv", Span.of("13/25", "12")), Cut("tape.mkv", Span.of(40, "86/2"), gain_db=-3)]
    made = render(cuts, "reel.mp4")              # Rendered: probe, frames, duration, the exact command, versions, sha256
    made.manifest()                              # the same as JSON: what an app stores beside the file (spec S8)

Choices that matter to an app:

- **Frame exact, from the source's own frames.** A cut `[start, end)` keeps the frames whose start lies in it
  (`mediatime.Span.frames`), no more and no fewer, so a cut found on a frame renders on that frame. Each cut is its own
  input, sought to half a frame before its first frame: ffmpeg's input seek decodes from the keyframe before and drops
  what comes before the seek point, so the first frame kept is the cut's first frame and a two-hour tape is not decoded
  from its start for a cut near its end. `trim` then keeps the cut's frame count. Constant frame rate is assumed (a
  tape, a camera file); a variable-rate phone file would need its timestamps mapped first.
- **Sound to the sample, never drifting.** Each cut's audio is resampled to `Output.audio_rate`, padded with silence
  where the file has less (or none), and trimmed to the samples between its edit-time start and end rounded once from
  the total, so the sound stays with the picture across any number of cuts. `gain_db` is applied per cut.
- **One look for every cut.** Interlaced footage is deinterlaced (bwdif, the field order `derive.interlacing` finds, as
  the proxy is) and the picture is the first file's display shape at the output height, square pixels; a file of
  another shape is fitted inside it with bars. The frame rate is the output's (`fps`, which only does anything when a
  source's rate differs).
- **Deterministic.** The same cuts, files, settings and ffmpeg build give the same bytes: bitexact flags, no metadata,
  and a fixed encoder thread count (x264's output depends on it). `Rendered` names the ffmpeg build, the libx264 and
  the full command, and the file's SHA-256, so an app can show what made a file and check that a render repeats.
- **`RECIPE`** is the version of this recipe; an app puts it in its render's parameters so a changed recipe is a new
  render.

The output is written atomically (`files.atomic_path`). The filter graph is passed on the command line; at about 300
characters a cut that stays under Windows' 32 767 until about a hundred cuts."""

from __future__ import annotations

import array
import dataclasses
import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import IO, Any, Literal

from strata_python import derive, effects, files, hwenc, media, mediatime
from strata_python import grade as colour  # not `grade`: `Cut.grade` is a field of that name
from strata_python.effects import Applied, blend, camera

#: The version of the recipe: raise it when the output changes for the same arguments.
RECIPE = 6  # 6: a cut is scaled to its display shape from an even coded height (as the camera plans it).
# 5: a focus pair is fitted to the difference of its shots.
# 4: vhs has interlacing, scan lines and lower resolution, and heaviness over time.
# 3: focus pulls are deeper and blend across the cut; vhs dropouts, tears and tracking noise redrawn.
# 2: SD sources converted to Rec.709 and the output tagged; optional per-cut grade and output look

# x264's output depends on its thread count, so it is fixed: the same file on a 4-core laptop and a 32-core server.
_X264_THREADS = 4


@dataclass(frozen=True)
class AudioStem:
    """One timeline-aligned audio stem (e.g. music, sfx, residual, or an isolated speaker track) mixed into a `Cut`."""

    path: str
    gain_db: float = 0.0
    mute: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "gain_db": self.gain_db, "mute": self.mute}


@dataclass(frozen=True)
class Cut:
    """A stretch `[span.start, span.end)` of a file, in its own time. `interlace` None finds it (`derive.interlacing`).
    When `audio_stems` is non-empty, those stems (aligned to the same source timeline) are mixed with per-stem `gain_db`/`mute`
    in place of the video file's own audio stream (at unity sum via `amix=normalize=0`, followed by `gain_db` and a peak limiter)."""

    path: str
    span: mediatime.Span
    gain_db: float = 0.0
    interlace: derive.Interlace | None = None
    audio_stems: tuple[AudioStem, ...] = ()
    #: The cut's colour fix (a shot's levels, white balance, saturation); None leaves it as converted. See `grade`.
    grade: colour.Grade | None = None
    #: Effects on this cut, in the order applied, with times in the cut's own time (0 is its first frame); see `effects`.
    effects: tuple[Applied, ...] = ()
    #: A look for this cut alone (a project's look on this source), a 3D `.cube`, laid on after `grade` and before the cuts are
    #: joined; `Output.look` is still the whole edit's, after it. A strength below 1 is baked into the table. See `grade.Look`.
    look: colour.Look | None = None


@dataclass(frozen=True)
class Gap:
    """Black picture and silence for `length` seconds (rounded to the output's frames), where an edit has nothing placed:
    a timeline's gap between two shots. It takes the output's size and rate; the first item of an edit must be a `Cut`
    (it says the size), and a gap carries no grade or effects of its own (an output effect still covers it)."""

    length: Fraction

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"a gap must be longer than nothing, not {self.length} s")


@dataclass(frozen=True)
class Output:
    """What the file is. `height` and `rate` None take the first cut's file's (never above it)."""

    height: int | None = None
    rate: mediatime.Rate | None = None
    crf: int = 18
    preset: str = "medium"
    audio_rate: int = 48000
    audio_bitrate: str = "192k"
    #: A keyframe every this many seconds, so the file seeks well in a browser.
    gop: Fraction = Fraction(2)
    #: A creative LUT for the whole edit, after its cuts are joined; None for none. See `colour.Look`.
    look: colour.Look | None = None
    #: Effects on the joined edit, after the look, with times in the edit's own time; see `effects`.
    effects: tuple[Applied, ...] = ()
    #: `"software"` (x264: the same bytes on every machine) or `"auto"` (the platform's hardware H.264 encoder when it has one and it
    #: works here, else software; see `hwenc`). Hardware is quicker but not bit-exact and takes `bitrate`, not `crf`.
    encoder: str = "software"
    #: The bitrate a hardware encoder is asked for (x264 uses `crf`).
    bitrate: str = "6M"

    def to_json(self) -> dict[str, Any]:
        extra = {} if self.encoder == "software" else {"encoder": self.encoder, "bitrate": self.bitrate}
        return {
            "height": self.height,
            "rate": None if self.rate is None else str(self.rate),
            "crf": self.crf,
            "preset": self.preset,
            "audio_rate": self.audio_rate,
            "audio_bitrate": self.audio_bitrate,
            "gop": mediatime.text(self.gop),
            "look": None if self.look is None else self.look.to_json(),
            "effects": [e.to_json() for e in self.effects],
            **extra,  # only when asked for, so a software output's JSON (and an app's key over it) is what it was
        }


@dataclass(frozen=True)
class Rendered:
    """What `render` made: the file's probe, its frame count and exact length, how it was made and its SHA-256."""

    probe: media.Probe
    frames: int
    duration: Fraction
    rate: mediatime.Rate
    width: int
    height: int
    command: list[str]
    ffmpeg: str
    sha256: str
    bytes: int
    cuts: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    output: dict[str, Any] = field(default_factory=dict[str, Any])
    #: The schedules of the effects on the joined edit (`Output.effects`); each cut's are in its own `cuts` entry.
    effects: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    def manifest(self) -> dict[str, Any]:
        """What made the file, as JSON (spec S8's render manifest, less the app's own part: which edit and revision)."""
        return {
            "recipe": RECIPE,
            "ffmpeg": self.ffmpeg,
            "command": self.command,
            "output": self.output,
            "cuts": self.cuts,
            "effects": self.effects,
            "file": {
                "sha256": self.sha256,
                "bytes": self.bytes,
                "frames": self.frames,
                "duration": mediatime.text(self.duration),
                "rate": str(self.rate),
                "width": self.width,
                "height": self.height,
            },
        }


def _seconds(t: Fraction) -> str:
    # ffmpeg reads decimal seconds; nine places is far inside a frame (and a sample at 48 kHz is 21 µs).
    return f"{float(t):.9f}"


def _display_aspect(v: media.Stream) -> Fraction:
    sar = str(v.raw.get("sample_aspect_ratio", "1:1"))
    num, _, den = sar.partition(":")
    pixel = Fraction(int(num), int(den)) if num.isdigit() and den.isdigit() and int(num) and int(den) else Fraction(1)
    return Fraction(v.width or 1, v.height or 1) * pixel


def _rate_of(info: media.Probe) -> mediatime.Rate:
    v = derive._video(info)  # pyright: ignore[reportPrivateUsage]
    for key in ("r_frame_rate", "avg_frame_rate"):
        text = str(v.raw.get(key, ""))
        if text and text not in ("0/0", "0"):
            return mediatime.Rate.parse(text)
    raise media.MediaError(f"{info.path} does not say its frame rate")


_VERSION = re.compile(rb"ffmpeg version (\S+)")
_X264 = re.compile(rb"x264 - core (\d+)[^\n]*")


def ffmpeg_version() -> str:
    """The ffmpeg build's version, as `ffmpeg -version` says it ("6.1.1-3ubuntu5")."""
    out = media.ffmpeg(["-version"], level="quiet")
    m = _VERSION.search(out)
    return m.group(1).decode() if m else out.split(b"\n", 1)[0].decode(errors="replace")


def render(
    cuts: Sequence[Cut | Gap],
    out: str | os.PathLike[str],
    *,
    output: Output = Output(),
    progress: Callable[[float], None] | None = None,
    timeout: float | None = None,
) -> Rendered:
    # A cut's look below full strength is a table written for this render, which also needs the folder.
    if not output.effects and not any(isinstance(c, Cut) and (c.effects or c.look is not None) for c in cuts):
        return _render(cuts, out, output, progress, timeout, "")
    # Effects keep command files and generated sound (and a partial look's table) in a folder that must outlive the ffmpeg run.
    with tempfile.TemporaryDirectory(prefix="strata-fx-") as work:
        return _render(cuts, out, output, progress, timeout, work)


def _render(
    cuts: Sequence[Cut | Gap],
    out: str | os.PathLike[str],
    output: Output,
    progress: Callable[[float], None] | None,
    timeout: float | None,
    work: str,
) -> Rendered:
    """Write `cuts`, one after another with no gap, to `out` (an MP4: H.264 at `output.crf`, AAC stereo), and say what was
    made and how. `progress(seconds)` as the output is written. ValueError for an empty edit or a cut with no frames."""
    if not cuts:
        raise ValueError("an edit with no cuts renders nothing")
    if not isinstance(cuts[0], Cut):
        raise ValueError("an edit must begin with a cut: a gap takes its size from the footage")
    infos = {c.path: media.probe(c.path) for c in cuts if isinstance(c, Cut)}
    first = infos[cuts[0].path]
    rate = output.rate or _rate_of(first)
    v0 = derive._video(first)  # pyright: ignore[reportPrivateUsage]
    if not v0.height or not v0.width:
        raise ValueError(f"{cuts[0].path} does not say its picture size")
    height = min(output.height or v0.height, v0.height)
    height -= height % 2
    # The first file's display shape (its pixel aspect included) is the output's; any other file is fitted inside it.
    width = 2 * round(height * _display_aspect(v0) / 2)

    args: list[str] = []
    graph: list[str] = []
    labels: list[str] = []
    described: list[dict[str, Any]] = []
    fields: dict[str, derive.Interlace] = {}
    at = Fraction(0)
    sample = 0
    total_frames = 0
    inp = 0
    chains: list[_Chain | None] = []  # one per item, in step with the labels: None for a gap
    fitted = _fit_transitions(cuts, infos, fields, rate, width, height, work, timeout)
    for k, c in enumerate(cuts):
        if isinstance(c, Gap):
            frames_out = math.floor(c.length * rate.fps + Fraction(1, 2))  # half a frame rounds up, not to even
            if frames_out < 1:
                raise ValueError(f"a gap of {c.length} s is shorter than a frame")
            end_sample = round((at + Fraction(frames_out) / rate.fps) * output.audio_rate)
            graph.append(
                f"color=c=black:s={width}x{height}:r={rate.fps.numerator}/{rate.fps.denominator},"
                f"trim=end_frame={frames_out},setsar=1,format=yuv420p[v{k}]"
            )
            graph.append(f"anullsrc=r={output.audio_rate}:cl=stereo,atrim=end_sample={end_sample - sample}[a{k}]")
            labels.append(f"[v{k}][a{k}]")
            described.append(
                {"gap": True, "length": mediatime.text(Fraction(frames_out) / rate.fps), "at": mediatime.text(at)}
            )
            at += Fraction(frames_out) / rate.fps
            sample = end_sample
            total_frames += frames_out
            chains.append(None)
            continue
        info = infos[c.path]
        own = _rate_of(info)
        kept = c.span.frames(own)
        if len(kept) == 0:
            raise ValueError(f"a cut of {c.path} keeps no frame: [{c.span.start}, {c.span.end})")
        first_frame = own.time_of(kept.start)
        # Half a frame early: the seek keeps frames from there, so the frame before the cut is dropped and its first kept.
        seek = max(Fraction(0), first_frame - own.frame_s / 2)
        v_in = inp
        inp += 1
        args += ["-ss", _seconds(seek), "-i", c.path]
        # A cut's own interlace wins; otherwise each file is measured once (it decodes up to 500 frames), not per cut.
        if c.interlace is not None:
            fi = c.interlace
        else:
            if c.path not in fields:
                fields[c.path] = derive.interlacing(c.path, info=info)
            fi = fields[c.path]
        length = Fraction(len(kept), 1) / own.fps
        frames_out = round(length * rate.fps)
        cut_fx = [effects.make_schedule(e, Fraction(frames_out) / rate.fps, rate) for e in fitted[k]]
        pre_fx = [sc for sc in cut_fx if effects.stage(sc.effect) == "pre"]
        post_fx = [sc for sc in cut_fx if effects.stage(sc.effect) != "pre"]
        if len(pre_fx) > 1:
            raise ValueError(
                "a cut takes one camera: its window is taken from the file's own pixels, so a second would need the first's "
                "picture; give the one camera more waypoints instead"
            )
        # A pre-fit effect (the camera) takes its window from the cut's picture at its display shape and gives the
        # output's shape, so the fit after it changes nothing.
        src_w, src_h = _display_shape(info)
        pre_video = [f for sc in pre_fx for f in effects.pre_fit_filters(sc, src_w, src_h, width, height)]
        video = _picture(
            c, info, fi, len(kept), own, frames_out, rate, width, height, work, f"{len(chains)}", pre=pre_video
        )
        for sched in post_fx:
            video += effects.video_filters(sched, width, height, work)
        chains.append(_Chain(c.path, seek, ",".join(video), frames_out, cut_fx, len(graph), v_in))
        graph.append("")  # the cut's picture, written once its neighbours are known
        # The samples this cut owns in the edit, rounded once from the edit's start so no error adds up.
        end_sample = round((at + Fraction(frames_out) / rate.fps) * output.audio_rate)
        samples = end_sample - sample
        preroll = round((first_frame - seek) * output.audio_rate)
        if c.audio_stems:
            active = [s for s in c.audio_stems if not s.mute]
            if not active:
                graph.append(f"anullsrc=r={output.audio_rate}:cl=stereo,atrim=end_sample={samples}[a{k}]")
            else:
                stem_labels: list[str] = []
                for j, st in enumerate(active):
                    s_in = inp
                    inp += 1
                    args += ["-ss", _seconds(seek), "-i", st.path]
                    gain = st.gain_db + c.gain_db if len(active) == 1 else st.gain_db
                    sa = [
                        f"aresample={output.audio_rate}",
                        "aformat=channel_layouts=stereo",
                        *([f"atrim=start_sample={preroll}"] if preroll else []),
                        "asetpts=N/SR/TB",
                        *([f"volume={gain}dB"] if gain else []),
                        "apad",
                        f"atrim=end_sample={samples}",
                    ]
                    lbl = f"a{k}" if len(active) == 1 else f"a{k}s{j}"
                    graph.append(f"[{s_in}:a:0]{','.join(sa)}[{lbl}]")
                    stem_labels.append(f"[{lbl}]")
                if len(active) > 1:
                    mix_chain = [
                        f"amix=inputs={len(active)}:duration=longest:normalize=0",
                        *([f"volume={c.gain_db}dB"] if c.gain_db else []),
                        "alimiter=limit=0.98:attack=5:release=50:level=0:latency=1",
                        f"atrim=end_sample={samples}",
                    ]
                    graph.append(f"{''.join(stem_labels)}{','.join(mix_chain)}[a{k}]")
        elif info.audio is not None:
            # The seek keeps sound from the seek point, half a frame before the first frame kept: trimmed here, or the
            # sound would run that much early against the picture.
            audio = [
                f"aresample={output.audio_rate}",
                "aformat=channel_layouts=stereo",
                *([f"atrim=start_sample={preroll}"] if preroll else []),
                "asetpts=N/SR/TB",
                *([f"volume={c.gain_db}dB"] if c.gain_db else []),
                "apad",
                f"atrim=end_sample={samples}",
            ]
            graph.append(f"[{v_in}:a:0]{','.join(audio)}[a{k}]")
        else:
            graph.append(f"anullsrc=r={output.audio_rate}:cl=stereo,atrim=end_sample={samples}[a{k}]")
        if any(effects.has_sound(sc) for sc in cut_fx):
            follows = any(effects.follows_level(sc) for sc in cut_fx)
            level = _level_offset(c, info, seek, Fraction(frames_out) / rate.fps, timeout) if follows else 0.0
            inp = _effect_sound(
                graph, args, inp, f"a{k}", cut_fx, samples, output.audio_rate, work, f"c{k}", None, level
            )
        labels.append(f"[v{k}][a{k}]")
        cut_desc: dict[str, Any] = {
            "path": c.path,
            "span": c.span.to_json(),
            "frames": [kept.start, kept.stop],
            "gain_db": c.gain_db,
            "interlace": fi,
            "at": mediatime.text(at),
        }
        if c.grade is not None and not c.grade.is_identity:
            cut_desc["grade"] = c.grade.to_json()
        if c.look is not None and c.look.strength > 0.0:
            cut_desc["look"] = c.look.to_json()
        if c.audio_stems:
            cut_desc["audio_stems"] = [s.to_json() for s in c.audio_stems]
        if cut_fx:
            cut_desc["effects"] = [sc.shifted(at).to_json() for sc in cut_fx]
        if pre_fx:
            # What the cameras used of this file, as ratios (so a later upscale can work out the source it needs).
            used = [camera.summary(sc, src_w, src_h, width, height) for sc in pre_fx if sc.effect == camera.NAME]
            cut_desc["camera"] = {"used_min": math.prod(u["used_min"] for u in used), "moves": used}
        described.append(cut_desc)
        at += Fraction(frames_out) / rate.fps
        sample = end_sample
        total_frames += frames_out
    inp = _pictures(graph, args, inp, chains, rate, width, height, work, timeout)
    look = output.look
    if any(effects.stage(e.effect) == "pre" for e in output.effects):
        raise ValueError(
            "the camera works on a cut's own picture before the fit, so it belongs on a Cut, not on an Output"
        )
    out_fx = [effects.make_schedule(e, at, rate) for e in output.effects]
    # Names the stream after the last step that touches it, so each optional step can be left out.
    final_v = "vf" if out_fx else "v"
    joined = "vj" if look is not None else final_v
    final_a = "ac" if any(effects.has_sound(s_) for s_ in out_fx) else "a"
    graph.append(f"{''.join(labels)}concat=n={len(cuts)}:v=1:a=1[{joined}][{final_a}]")
    if look is not None:
        clut = None
        if look.kind == "haldclut":
            clut = inp
            inp += 1
            args += ["-i", look.path]
        graph += colour.look_graph(look, "vj", clut, final_v)
    if out_fx:
        chain = [f for sc in out_fx for f in effects.video_filters(sc, width, height, work)]
        graph.append(f"[{final_v}]{','.join(chain) if chain else 'null'}[v]")
        if final_a != "a":
            total_samples = round(at * output.audio_rate)
            inp = _effect_sound(
                graph, args, inp, "a", out_fx, total_samples, output.audio_rate, work, "o", source=final_a
            )

    keyint = str(max(1, round(rate.fps * output.gop)))
    video_args, used = hwenc.video_args(output.encoder, preset=output.preset, crf=output.crf, bitrate=output.bitrate)
    # Taken before the encode: a LUT file changed while ffmpeg runs must not be what the manifest names.
    output_json = output.to_json()
    if output.encoder != "software":
        output_json["encoder_used"] = (
            used  # what `auto` chose on this machine, so the manifest says how the bytes were made
        )
    with files.atomic_path(out) as tmp:
        command = [
            *args,
            "-filter_complex", ";".join(graph),
            "-map", "[v]", "-map", "[a]",
            *video_args,
            "-g", keyint, "-keyint_min", keyint, "-sc_threshold", "0", "-threads", str(_X264_THREADS),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            # Written into the H.264 itself as well: some ffmpeg builds leave primaries and curve out of the stream's
            # VUI when only the codec context says them (a CI runner's did, 2026-12-07).
            *(["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv"] if used == "libx264" else []),
            "-c:a", "aac", "-b:a", output.audio_bitrate, "-ar", str(output.audio_rate),
            "-map_metadata", "-1", "-map_chapters", "-1",
            "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
            "-movflags", "+faststart", "-f", "mp4", tmp,
        ]  # fmt: skip
        media.ffmpeg(command, progress=progress, timeout=timeout)
        with open(tmp, "rb") as f:
            head = f.read(1 << 20)
        x264 = _X264.search(head)
    probe = media.probe(out)
    shown = [os.fspath(out) if a == tmp else a for a in command]
    return Rendered(
        probe=probe,
        frames=total_frames,
        duration=at,
        rate=rate,
        width=width,
        height=height,
        command=shown,
        ffmpeg=ffmpeg_version() + (f" (x264 core {x264.group(1).decode()})" if x264 else ""),
        sha256=files.sha256_hex(out),
        bytes=os.path.getsize(out),
        cuts=described,
        effects=[sc.to_json() for sc in out_fx],
        output=output_json,
    )


def _display_shape(info: media.Probe) -> tuple[int, int]:
    """The cut's picture at its display shape, square pixels and an even height: what the first `scale` of `_picture` makes."""
    v = derive._video(info)  # pyright: ignore[reportPrivateUsage]
    h = (v.height or 2) // 2 * 2
    return int(float(_display_aspect(v)) * h / 2) * 2, h


def _picture(
    c: Cut,
    info: media.Probe,
    fi: derive.Interlace,
    kept: int,
    own: mediatime.Rate,
    frames_out: int,
    rate: mediatime.Rate,
    width: int,
    height: int,
    work: str,
    tag: str,
    pre: Sequence[str] = (),
) -> list[str]:
    """A cut's picture as the output has it, before its effects: deinterlaced, on the output's frames, in the output's
    shape and colourspace, with the cut's own colour fix. `pre` is what goes before the fit (a camera's window)."""
    src_w, src_h = _display_shape(info)
    return [
        *derive._deinterlace(fi),  # pyright: ignore[reportPrivateUsage]
        f"trim=end_frame={kept}",
        f"setpts=N/({own.fps.numerator}/{own.fps.denominator})/TB",
        f"fps={rate.fps.numerator}/{rate.fps.denominator}",
        f"trim=end_frame={frames_out}",
        # Display shape first (square pixels), then fitted into the output's box, letterboxed if it differs.
        # An even height (colorspace refuses odd sizes) and TV range (a full-range file is converted, never just relabelled;
        # the format is named because a yuvj420p stream would otherwise stay full range whatever out_range says).
        f"scale=w={src_w}:h={src_h}:out_range=tv,setsar=1,format=yuv420p",
        # One colourspace for every cut: SD tape (601) to Rec.709, then the cut's own fix in it.
        *colour.to_709(colour.source_colour(derive._video(info))),  # pyright: ignore[reportPrivateUsage]
        *colour.fix_filters(c.grade),
        *pre,
        *colour.cut_look_filters(c.look, work, tag),
        f"scale=w={width}:h={height}:force_original_aspect_ratio=decrease:force_divisible_by=2",
        f"pad=w={width}:h={height}:x=(ow-iw)/2:y=(oh-ih)/2,setsar=1",
        "format=yuv420p",
    ]


#: Frames at each side of a cut that are looked at to tell how different the two shots are, and the size they are shrunk to.
_LOOK_FRAMES = 6
_LOOK_SIZE = (48, 36)


def _fit_transitions(
    cuts: Sequence[Cut | Gap],
    infos: dict[str, media.Probe],
    fields: dict[str, derive.Interlace],
    rate: mediatime.Rate,
    width: int,
    height: int,
    work: str,
    timeout: float | None,
) -> list[tuple[effects.Applied, ...]]:
    """Each cut's effects, where a focus pair that fits itself to its shots has its `difference` measured and set on both
    halves (the same number, so the blur at the cut is the same on both sides). A pair is a focus filter leaving at the
    end of a cut and one arriving at the start of the next, with no gap, both with `adapt` on and `blend` above 0 and no
    difference set; anything else is left as it is."""
    out: list[tuple[effects.Applied, ...]] = [() if isinstance(c, Gap) else c.effects for c in cuts]
    half = rate.frame_s / 2
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        if not isinstance(a, Cut) or not isinstance(b, Cut):
            continue
        a_len = (
            Fraction(round(len(a.span.frames(_rate_of(infos[a.path]))) * rate.fps / _rate_of(infos[a.path]).fps))
            / rate.fps
        )
        leaving = next(
            (e for e in out[k] if _wants_fit(e, "out") and (e.end is None or abs(e.end - a_len) <= half)), None
        )
        arriving = next((e for e in out[k + 1] if _wants_fit(e, "in") and e.start <= half), None)
        if leaving is None or arriving is None:
            continue
        measured = _measure(a, b, infos, fields, rate, width, height, work, f"fit{k}", timeout)
        out[k] = tuple(_with_difference(e, measured) if e is leaving else e for e in out[k])
        out[k + 1] = tuple(_with_difference(e, measured) if e is arriving else e for e in out[k + 1])
    return out


def _wants_fit(e: effects.Applied, side: str) -> bool:
    p = e.params
    return e.effect == "focus" and p["side"] == side and bool(p["adapt"]) and p["difference"] < 0 and p["blend"] > 0


def _with_difference(e: effects.Applied, value: float) -> effects.Applied:
    return dataclasses.replace(e, params={**e.params, "difference": round(value, 3)})


def _measure(
    a: Cut,
    b: Cut,
    infos: dict[str, media.Probe],
    fields: dict[str, derive.Interlace],
    rate: mediatime.Rate,
    width: int,
    height: int,
    work: str,
    tag: str,
    timeout: float | None,
) -> float:
    """How different the end of `a` and the start of `b` look, 0 to 1 (`effects.blend.difference`): the last and first
    moments of each, as they will be in the output, shrunk."""
    sides: list[list[bytes]] = []
    w, h = _LOOK_SIZE
    for c, last in ((a, True), (b, False)):
        info = infos[c.path]
        own = _rate_of(info)
        kept = c.span.frames(own)
        seek = max(Fraction(0), own.time_of(kept.start) - own.frame_s / 2)
        if c.interlace is not None:
            fi = c.interlace
        else:
            if c.path not in fields:
                fields[c.path] = derive.interlacing(c.path, info=info)
            fi = fields[c.path]
        frames_out = round(Fraction(len(kept)) / own.fps * rate.fps)
        first = max(0, frames_out - _LOOK_FRAMES) if last else 0
        chain = _picture(c, info, fi, len(kept), own, frames_out, rate, width, height, work, f"{tag}{int(last)}")
        raw = media.ffmpeg(
            ["-ss", _seconds(seek), "-i", c.path, "-map", "0:v:0", "-vf",
             f"{','.join(chain)},trim=start_frame={first}:end_frame={first + _LOOK_FRAMES},"
             f"scale=w={w}:h={h}:flags=area:in_color_matrix=bt709,format=rgb24",
             "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
            timeout=timeout,
        )  # fmt: skip
        size = w * h * 3
        got = [raw[i : i + size] for i in range(0, len(raw) - size + 1, size)]
        if not got:
            raise media.MediaError(f"no frames of {c.path} to compare")
        sides.append(got)
    return blend.difference(sides[0], sides[1], w, h)


@dataclass(frozen=True)
class _Chain:
    """One cut's picture before it is written into the graph: enough to run it again on its own."""

    path: str
    seek: Fraction
    filters: str
    frames: int
    effects: list[effects.Schedule]
    #: Where in the graph its line goes, and its input number.
    line: int
    input: int


def _blend_frames(c: _Chain, side: str, rate: mediatime.Rate) -> int:
    """How many frames of `c` next to the cut belong to a focus blend on that side (0 for none)."""
    for s in c.effects:
        if s.effect != "focus" or s.params["side"] != side:
            continue
        at_end = s.origin + s.duration == Fraction(c.frames) / rate.fps
        if (side == "out" and at_end) or (side == "in" and not s.origin):
            frames = next((round((e.end - e.start) * rate.fps) for e in s.events if e.kind == "blend"), 0)
            if frames:
                return frames
    return 0


def _pictures(
    graph: list[str],
    args: list[str],
    inp: int,
    chains: Sequence[_Chain | None],
    rate: mediatime.Rate,
    width: int,
    height: int,
    work: str,
    timeout: float | None,
) -> int:
    """Write each cut's picture into its line of the graph. Where one cut ends in a focus blend and the next starts with
    one, the frames either side of the cut are made first (both blurred, mixed in `effects.blend`, an eighth of the size,
    since nothing finer is left in them) and take the place of the cut's own. Returns the next input number."""
    heads: dict[int, tuple[str, int]] = {}  # cut -> (the made frames, how many)
    tails: dict[int, tuple[str, int]] = {}
    for k in range(len(chains) - 1):
        a, b = chains[k], chains[k + 1]
        if a is None or b is None:  # a gap between two cuts is no neighbour to blend with
            continue
        h = min(_blend_frames(a, "out", rate), _blend_frames(b, "in", rate))
        if not h:
            continue
        # mixed small, but never smaller than the blur allows: a light blur still has detail to keep
        sigma = min(float(s.params["peak_sigma"]) for c in (a, b) for s in c.effects if s.effect == "focus")
        shrink = max(2, min(8, int(sigma / 4)))
        small = (max(2, width // shrink), max(2, height // shrink))
        size = small[0] * small[1] * 3
        sides: list[list[bytes]] = []
        for c, first in ((a, a.frames - h), (b, 0)):
            raw = media.ffmpeg(
                ["-ss", _seconds(c.seek), "-i", c.path, "-map", "0:v:0", "-vf",
                 f"{c.filters},trim=start_frame={first}:end_frame={first + h},"
                 f"scale=w={small[0]}:h={small[1]}:flags=area:in_color_matrix=bt709,format=rgb24",
                 "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
                timeout=timeout,
            )  # fmt: skip
            got = [raw[i : i + size] for i in range(0, len(raw) - size + 1, size)]
            if not got:
                raise media.MediaError(f"no frames of {c.path} to blend")
            sides.append((got + [got[-1]] * h)[:h])  # a file that ends early holds its last frame
        path = os.path.join(work, f"blend-{k}.rgb")
        with open(path, "wb") as f:
            f.write(blend.crossfade(sides[0], sides[1]))
        args += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{small[0]}x{small[1]}", "-r", str(rate), "-i", path]
        up = f"scale=w={width}:h={height}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1"
        graph.append(f"[{inp}:v]split[bx{k}][by{k}]")
        graph.append(f"[bx{k}]trim=end_frame={h},setpts=PTS-STARTPTS,{up}[tail{k}]")
        graph.append(f"[by{k}]trim=start_frame={h},setpts=PTS-STARTPTS,{up}[head{k + 1}]")
        tails[k], heads[k + 1] = (f"[tail{k}]", h), (f"[head{k + 1}]", h)
        inp += 1
    fps = f"{rate.fps.numerator}/{rate.fps.denominator}"
    for k, c in enumerate(chains):
        if c is None:
            continue
        head, h0 = heads.get(k, ("", 0))
        tail, h1 = tails.get(k, ("", 0))
        source = f"[{c.input}:v:0]{c.filters}"
        if not head and not tail:
            graph[c.line] = f"{source}[v{k}]"
            continue
        parts = [p for p in (head, f"[own{k}]", tail) if p]
        graph[c.line] = (
            f"{source},trim=start_frame={h0}:end_frame={c.frames - h1},setpts=PTS-STARTPTS[own{k}];"
            f"{''.join(parts)}concat=n={len(parts)}:v=1:a=0,setpts=N/({fps})/TB,setsar=1[v{k}]"
        )
    return inp


#: The loudness (RMS, dB below full scale) an effect's sound level is written for.
_USUAL_DB = -28.0


def _power(path: str, seek: Fraction, length: Fraction, timeout: float | None) -> float:
    """The mean square (full scale 1) of a stretch of a file's sound."""
    raw = media.ffmpeg(
        ["-ss", _seconds(seek), "-t", _seconds(length), "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", "8000",
         "-f", "s16le", "-"],
        timeout=timeout,
    )  # fmt: skip
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    return sum(x * x for x in samples) / max(1, len(samples)) / 32768**2


def _level_offset(c: Cut, info: media.Probe, seek: Fraction, length: Fraction, timeout: float | None) -> float:
    """How much louder than usual the sound a cut plays is, in dB, within limits; 0 for silence. That sound is its stems
    (muted ones left out, each with its gain) when it has them, else the file's own; the cut's gain either way."""
    if c.audio_stems:
        power = sum(_power(s.path, seek, length, timeout) * 10 ** (s.gain_db / 10) for s in c.audio_stems if not s.mute)
    else:
        power = _power(c.path, seek, length, timeout) if info.audio is not None else 0.0
    power *= 10 ** (c.gain_db / 10)
    if power < 1e-6:
        return 0.0
    return round(max(-15.0, min(12.0, 10 * math.log10(power) - _USUAL_DB)), 2)


def _effect_sound(
    graph: list[str],
    args: list[str],
    inp: int,
    label: str,
    schedules: Sequence[effects.Schedule],
    samples: int,
    audio_rate: int,
    work: str,
    tag: str,
    source: str | None = None,
    level_db: float = 0.0,
) -> int:
    """Put the effects' sound on stream `label`: their processing filters on it, then each generated stem mixed in.
    Without `source` the stream is the last step already in `graph` (a cut's own sound, ending `[label]`); with it
    the stream is `source`. Returns the next input number."""
    if source is None:
        tail = f"[{label}]"
        if not graph[-1].endswith(tail):
            raise ValueError(f"expected the stream {label} to end the graph, not {graph[-1][-40:]}")
        graph[-1] = graph[-1][: -len(tail)] + f"[{label}in{tag}]"
        cur = f"{label}in{tag}"
    else:
        cur = source
    # In the order given, as every effect is: each one's processing acts on the sound so far (the footage and the stems of the
    # effects before it), then its own generated stem is mixed in. So a mute after a hiss silences the hiss, and one before it does not.
    mixed = False
    for j, sc in enumerate(schedules):
        steps = effects.audio_filters(sc, work)
        if steps:
            graph.append(f"[{cur}]{','.join(steps)}[{label}pr{tag}{j}]")
            cur = f"{label}pr{tag}{j}"
        wav_path = os.path.join(work, f"fx-{tag}-{j}.wav")
        if not effects.audio_wav(sc, wav_path, audio_rate, level_db if effects.follows_level(sc) else 0.0):
            continue
        n = inp
        inp += 1
        args += ["-i", wav_path]
        graph.append(
            f"[{n}:a:0]aresample={audio_rate},aformat=channel_layouts=stereo,apad,atrim=end_sample={samples}[{label}fx{tag}{j}]"
        )
        graph.append(f"[{cur}][{label}fx{tag}{j}]amix=inputs=2:duration=first:normalize=0[{label}mx{tag}{j}]")
        cur = f"{label}mx{tag}{j}"
        mixed = True
    if mixed:
        graph.append(
            f"[{cur}]alimiter=limit=0.98:attack=5:release=50:level=0:latency=1,atrim=end_sample={samples}[{label}]"
        )
    else:
        graph.append(f"[{cur}]anull[{label}]")
    return inp


# --- stream copy -----------------------------------------------------------------------------------------------------

#: Codecs that mux cleanly into fragmented MP4 (`frag_keyframe+empty_moov+default_base_moof`) with `-c copy`.
#: Everything else (such as DV, FFV1 or uncompressed PCM from camcorder captures) streams as Matroska instead.
MP4_VIDEO = frozenset({"h264", "hevc", "mpeg4", "mpeg2video", "av1", "vp9", "mjpeg"})
MP4_AUDIO = frozenset({"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"})

STREAM_CHUNK_BYTES = 65536


@dataclass(frozen=True)
class StreamContainer:
    """Output container for a streamed `-c copy` clip (`MP4` or `MKV`)."""

    format: str
    ext: str
    media_type: str
    extra_args: tuple[str, ...] = ()


MP4 = StreamContainer(
    format="mp4",
    ext="mp4",
    media_type="video/mp4",
    extra_args=("-movflags", "frag_keyframe+empty_moov+default_base_moof"),
)
MKV = StreamContainer(format="matroska", ext="mkv", media_type="video/x-matroska")


def stream_container(probe: media.Probe) -> StreamContainer:
    """Fragmented MP4 when every video and audio stream fits in MP4, else Matroska (which accepts every codec)."""
    video = probe.video
    if video is None or video.codec not in MP4_VIDEO:
        return MKV
    audio = [s for s in probe.streams if s.kind == "audio"]
    if all(s.codec in MP4_AUDIO for s in audio):
        return MP4
    return MKV


def stream_copy_command(path: str | os.PathLike[str], span: mediatime.Span, container: StreamContainer) -> list[str]:
    """The ffmpeg command that stream-copies `span` of `path` to stdout without re-encoding, preserving A/V sync.

    Input-side `-ss` and `-to` seek video and audio together to the preceding keyframe and stop at `span.end` in the
    input timeline; `-avoid_negative_ts make_zero` shifts all streams together so timestamps start at zero."""
    if span.end <= span.start:
        raise ValueError(f"clip span must be non-empty, got {span.start} to {span.end}")
    cmd = [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error"]
    if span.start > 0:
        cmd.extend(["-ss", f"{float(span.start):.6f}"])
    cmd.extend(
        [
            "-to",
            f"{float(span.end):.6f}",
            "-i",
            os.fspath(path),
            # Keep the first video stream and any audio streams; drop data/timecode tracks that break MP4 muxing.
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-f",
            container.format,
            *container.extra_args,
            "pipe:1",
        ]
    )
    return cmd


def stream_copy(
    path: str | os.PathLike[str],
    span: mediatime.Span,
    *,
    container: StreamContainer | None = None,
    probe: media.Probe | None = None,
    chunk_size: int = STREAM_CHUNK_BYTES,
) -> tuple[StreamContainer, Iterator[bytes]]:
    """Stream `span` of `path` directly from ffmpeg with `-c copy` (zero re-encoding, no temporary output file).

    Reads the first chunk before returning so an unreadable file fails with `media.MediaError` before HTTP headers are
    sent; closing the iterator terminates ffmpeg so a cancelled download never leaves a stray process."""
    chosen = container or stream_container(probe if probe is not None else media.probe(path))
    cmd = stream_copy_command(path, span, chosen)
    # A temporary file for stderr avoids pipe deadlocks if ffmpeg emits warnings on damaged frames while streaming.
    err_file = tempfile.TemporaryFile()  # noqa: SIM115 - closed when the streaming generator finishes or is closed
    proc = subprocess.Popen(  # noqa: S603 - our own ffmpeg command
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=err_file,
    )
    stdout = proc.stdout
    if stdout is None:
        _stop(proc)
        err_file.close()
        raise media.MediaError("ffmpeg stdout pipe was not opened")
    try:
        first = stdout.read(chunk_size)
    except Exception:
        stdout.close()
        _stop(proc)
        err_file.close()
        raise
    name = os.path.basename(str(os.fspath(path)))
    if not first:
        stdout.close()
        rc = proc.wait()
        try:
            tail = _stderr_tail(err_file, rc)
        finally:
            err_file.close()
        raise media.MediaError(f"ffmpeg could not stream-copy {name}: {tail}")

    return chosen, _StreamChunks(proc, stdout, err_file, first, chunk_size, name)


def _stderr_tail(err_file: IO[bytes], rc: int) -> str:
    err_file.seek(0)
    detail = err_file.read().decode("utf-8", errors="replace").strip().splitlines()
    return " | ".join(detail[-4:]) if detail else f"exit {rc}"


class _StreamChunks(Iterator[bytes]):
    """Chunk iterator over a running ffmpeg subprocess.

    Unlike a plain generator, `close()` cleans up the process and file handles even before the first `next()`, and
    normal EOF checks ffmpeg's exit status so a mid-stream failure raises `media.MediaError` instead of truncating."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        stdout: IO[bytes],
        err_file: IO[bytes],
        first: bytes,
        chunk_size: int,
        name: str,
    ) -> None:
        self._proc = proc
        self._stdout = stdout
        self._err_file = err_file
        self._first: bytes | None = first
        self._chunk_size = chunk_size
        self._name = name
        self._closed = False

    def __iter__(self) -> _StreamChunks:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        if self._first is not None:
            chunk, self._first = self._first, None
            return chunk
        chunk = self._stdout.read(self._chunk_size)
        if chunk:
            return chunk
        self._finish()
        raise StopIteration

    def _finish(self) -> None:
        self._closed = True
        try:
            self._stdout.close()
            rc = self._proc.wait()
            if rc:
                raise media.MediaError(f"ffmpeg could not stream-copy {self._name}: {_stderr_tail(self._err_file, rc)}")
        finally:
            self._err_file.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._stdout.close()
        finally:
            try:
                _stop(self._proc)
            finally:
                self._err_file.close()

    def __del__(self) -> None:
        self.close()


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    else:
        proc.wait()


def frame_step(probe: media.Probe) -> Fraction:
    """Duration of one video frame from `probe`, using the exact rational stream rate when present (e.g.
    `Fraction(1001, 30000)` for `30000/1001`), else `probe.video.fps`, defaulting to `1/30` s."""
    if probe.video is not None:
        try:
            return _rate_of(probe).frame_s
        except (media.MediaError, ValueError):
            pass
        if probe.video.fps and math.isfinite(probe.video.fps) and probe.video.fps > 0:
            rate = mediatime.rational(f"{probe.video.fps:.6f}")
            if rate > 0:
                return Fraction(1, 1) / rate
    return Fraction(1, 30)


def render_still(
    cuts: Sequence[Cut | Gap],
    output: Output = Output(),
    *,
    offset_s: float = 0.0,
    timeout_s: float = 120.0,
) -> bytes:
    """Render `cuts` at full display resolution (square pixels, `crf=0` lossless software H.264) through `render()`
    and extract one lossless PNG frame at `offset_s` seconds (seeking with `-ss` when `offset_s > 0.0005`).

    `cuts` is rendered in full to a temporary lossless file before seeking, so callers should pass a short window
    around the target frame (e.g. a couple of frames) rather than an entire programme. Raises `ValueError` if no frame
    can be extracted."""
    lossless_out = dataclasses.replace(output, height=None, crf=0, preset="ultrafast", encoder="software")
    with tempfile.TemporaryDirectory(prefix="strata-still-") as tmp_dir:
        tmp_mp4 = os.path.join(tmp_dir, "still.mp4")
        render(cuts, tmp_mp4, output=lossless_out, timeout=timeout_s)
        args: list[str] = []
        if offset_s > 0.0005:
            args += ["-ss", f"{offset_s:.6f}"]
        args += ["-i", tmp_mp4, "-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1"]
        png = media.ffmpeg(args, timeout=timeout_s)
        if not png:
            raise ValueError("could not extract a video frame at that timestamp")
        return png


INTRA_ONLY_VIDEO = frozenset({"prores", "mjpeg", "dnxhd", "utvideo", "huffyuv", "rawvideo", "v210", "png"})
SMART_CUT_ENCODERS: dict[str, str] = {"h264": "libx264", "ffv1": "ffv1"}
_PROFILE_MAP: dict[str, str] = {
    "constrained baseline": "baseline",
    "baseline": "baseline",
    "main": "main",
    "high": "high",
    "high 10": "high10",
    "high 4:2:2": "high422",
    "high 4:4:4 predictive": "high444",
}


@dataclass(frozen=True)
class SmartCutPlan:
    """How `[start_frame, end_frame)` will be cut: pure stream copy, smart-cut (re-encoded edges + copied middle),
    or full frame-exact re-encode."""

    mode: Literal["copy", "smart", "reencode"]
    start_frame: int
    end_frame: int
    rate: mediatime.Rate
    head: tuple[int, int] | None = None
    middle: tuple[int, int] | None = None
    tail: tuple[int, int] | None = None


def _probe_keyframes(
    path: str | os.PathLike[str],
    rate: mediatime.Rate,
    *,
    start_time: Fraction = Fraction(0),
    timeout: float = 120.0,
) -> dict[int, Fraction]:
    """Return `{frame_index: min(pts, dts)}` for all video keyframes in `path` without decoding video frames."""
    cmd = [
        media.tool("ffprobe"),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,dts_time,flags",
        "-of",
        "json",
        os.fspath(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)  # noqa: S603
    except subprocess.TimeoutExpired as e:
        raise media.MediaError(f"ffprobe timed out reading keyframes of {os.path.basename(os.fspath(path))}") from e
    if res.returncode != 0:
        raise media.MediaError(
            f"ffprobe could not read keyframes of {os.path.basename(os.fspath(path))}: {res.stderr.strip()}"
        )
    data: dict[str, Any] = json.loads(res.stdout or "{}")
    packets: list[dict[str, Any]] = data.get("packets") or []
    keyframes: dict[int, Fraction] = {}
    for pkt in packets:
        if "K" not in str(pkt.get("flags") or ""):
            continue
        raw_pts = pkt.get("pts_time")
        raw_dts = pkt.get("dts_time")
        pts = mediatime.rational(str(raw_pts)) if raw_pts is not None and raw_pts != "N/A" else None
        dts = mediatime.rational(str(raw_dts)) if raw_dts is not None and raw_dts != "N/A" else None
        ref = pts if pts is not None else dts
        if ref is None:
            continue
        idx = round((ref - start_time) * rate.fps)
        if idx >= 0 and idx not in keyframes:
            keyframes[idx] = min(pts, dts) if (pts is not None and dts is not None) else ref
    return keyframes


def probe_keyframe_frames(
    path: str | os.PathLike[str],
    rate: mediatime.Rate,
    *,
    start_time: Fraction = Fraction(0),
    timeout: float = 120.0,
) -> list[int]:
    """Return sorted zero-based frame indices of all video keyframes in `path` without decoding video frames."""
    return sorted(_probe_keyframes(path, rate, start_time=start_time, timeout=timeout))


def plan_smart_cut(
    start_frame: int,
    end_frame: int,
    *,
    keyframe_frames: Sequence[int],
    total_frames: int | None,
    codec: str | None,
    rate: mediatime.Rate,
) -> SmartCutPlan:
    """Plan a frame-exact cut of `[start_frame, end_frame)`: stream-copy whole GOPs where possible and re-encode
    only the partial leading/trailing GOPs."""
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError(f"frame range must be non-empty with start >= 0, got [{start_frame}, {end_frame})")
    if codec in INTRA_ONLY_VIDEO:
        return SmartCutPlan(
            mode="copy", start_frame=start_frame, end_frame=end_frame, rate=rate, middle=(start_frame, end_frame)
        )
    if codec not in SMART_CUT_ENCODERS:
        return SmartCutPlan(
            mode="reencode", start_frame=start_frame, end_frame=end_frame, rate=rate, head=(start_frame, end_frame)
        )
    at_eof = total_frames is not None and end_frame >= total_frames
    k_in = next((k for k in keyframe_frames if start_frame <= k <= end_frame), None)
    k_out = end_frame if at_eof else next((k for k in reversed(keyframe_frames) if start_frame <= k <= end_frame), None)
    if k_in is None or k_out is None or k_in >= k_out:
        return SmartCutPlan(
            mode="reencode", start_frame=start_frame, end_frame=end_frame, rate=rate, head=(start_frame, end_frame)
        )
    if k_in == start_frame and (at_eof or k_out == end_frame):
        return SmartCutPlan(
            mode="copy", start_frame=start_frame, end_frame=end_frame, rate=rate, middle=(start_frame, end_frame)
        )
    head = (start_frame, k_in) if start_frame < k_in else None
    tail = (k_out, end_frame) if k_out < end_frame else None
    return SmartCutPlan(
        mode="smart",
        start_frame=start_frame,
        end_frame=end_frame,
        rate=rate,
        head=head,
        middle=(k_in, k_out),
        tail=tail,
    )


def _stream_start_time(video: media.Stream) -> Fraction:
    raw = video.raw.get("start_time")
    if raw is None or raw == "N/A":
        return Fraction(0)
    try:
        val = mediatime.rational(str(raw))
        return val if val > 0 else Fraction(0)
    except ValueError:
        return Fraction(0)


def _format_start_time(info: media.Probe) -> Fraction:
    fmt: dict[str, Any] = info.raw.get("format") or {}
    raw: Any = fmt.get("start_time")
    if raw is None or raw == "N/A":
        return Fraction(0)
    try:
        val = mediatime.rational(str(raw))
        return val if val > 0 else Fraction(0)
    except ValueError:
        return Fraction(0)


def _timescale_of(video: media.Stream) -> int | None:
    tb = str(video.raw.get("time_base") or "")
    if "/" in tb:
        num_s, den_s = tb.split("/", 1)
        if num_s == "1" and den_s.isdigit() and int(den_s) > 0:
            return int(den_s)
    return None


def _encode_args(video: media.Stream, codec: str, crf: int, *, mp4: bool) -> list[str]:
    encoder = SMART_CUT_ENCODERS.get(codec, "libx264")
    pix_fmt = str(video.raw.get("pix_fmt") or "yuv420p")
    if encoder == "ffv1":
        return ["-c:v", "ffv1", "-g", "1", "-pix_fmt", pix_fmt]
    args = ["-c:v", encoder, "-crf", str(crf), "-preset", "fast", "-pix_fmt", pix_fmt]
    if encoder == "libx264":
        prof = _PROFILE_MAP.get(str(video.raw.get("profile") or "").lower())
        if prof and pix_fmt == "yuv420p":
            args += ["-profile:v", prof]
    if mp4:
        ts = _timescale_of(video)
        if ts is not None:
            args += ["-video_track_timescale", str(ts)]
    return args


def _run_ffmpeg(cmd: list[str], label: str, *, timeout: float = 600.0) -> None:
    try:
        res = subprocess.run(  # noqa: S603
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        raise media.MediaError(f"ffmpeg timed out during {label}") from e
    if res.returncode != 0:
        tail = " | ".join(res.stderr.strip().splitlines()[-4:]) or f"exit {res.returncode}"
        raise media.MediaError(f"ffmpeg failed during {label}: {tail}")


def _encode_video_segment(
    src: str,
    out: str,
    start_frame: int,
    end_frame: int,
    rate: mediatime.Rate,
    start_time: Fraction,
    video: media.Stream,
    codec: str,
    crf: int,
    *,
    mp4: bool,
) -> None:
    seek_t = start_time + (rate.time_of(start_frame) - rate.frame_s / 2 if start_frame > 0 else Fraction(0))
    cmd = [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-y"]
    if seek_t > 0:
        cmd += ["-ss", f"{float(seek_t):.6f}"]
    cmd += [
        "-i",
        src,
        "-map",
        "0:v:0",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-an",
        "-frames:v",
        str(end_frame - start_frame),
        *_encode_args(video, codec, crf, mp4=mp4),
        out,
    ]
    _run_ffmpeg(cmd, "smart-cut edge encode")


def _copy_video_segment(
    src: str,
    out: str,
    start_frame: int,
    end_frame: int,
    rate: mediatime.Rate,
    start_time: Fraction,
    *,
    keyframe_time: Fraction | None = None,
    timescale: int | None = None,
) -> None:
    cmd = [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-y"]
    if start_frame > 0:
        # Coarse input-side `-ss` jumps near `start_frame` via the container index, and output-side `-ss` skips packets
        # without decoding up to `start_frame`'s exact keyframe (handling both Matroska cluster granularity and B-frame
        # DTS < PTS reorder delay). `-frames:v` stops on the exact packet count with zero B-frame bleed.
        base = keyframe_time if keyframe_time is not None else start_time + rate.time_of(start_frame)
        target = max(Fraction(0), base - rate.frame_s / 2)
        coarse = max(Fraction(0), target - Fraction(2))
        if coarse > 0:
            cmd += ["-ss", f"{float(coarse):.6f}"]
        cmd += ["-i", src]
        if target > coarse:
            cmd += ["-ss", f"{float(target - coarse):.6f}"]
    else:
        cmd += ["-i", src]
    cmd += [
        "-map",
        "0:v:0",
        "-an",
        "-frames:v",
        str(end_frame - start_frame),
        "-c:v",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
    ]
    if timescale is not None:
        cmd += ["-video_track_timescale", str(timescale)]
    cmd.append(out)
    _run_ffmpeg(cmd, "smart-cut middle copy")


def _full_reencode(
    src: str,
    out: str,
    start_frame: int,
    end_frame: int,
    rate: mediatime.Rate,
    start_time: Fraction,
    probe: media.Probe,
    video: media.Stream,
    codec: str,
    crf: int,
    container: StreamContainer,
) -> None:
    mp4 = container.format == "mp4"
    v_seek = start_time + (rate.time_of(start_frame) - rate.frame_s / 2 if start_frame > 0 else Fraction(0))
    a_seek = start_time + rate.time_of(start_frame)
    a_dur = rate.time_of(end_frame - start_frame)
    cmd = [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-y"]
    if v_seek > 0:
        cmd += ["-ss", f"{float(v_seek):.6f}"]
    cmd += ["-i", src]
    has_audio = probe.audio is not None
    if has_audio:
        if a_seek > 0:
            cmd += ["-ss", f"{float(a_seek):.6f}"]
        cmd += ["-t", f"{float(a_dur):.6f}", "-i", src]
    cmd += [
        "-map",
        "0:v:0",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-frames:v",
        str(end_frame - start_frame),
        *_encode_args(video, codec, crf, mp4=mp4),
    ]
    if has_audio:
        cmd += ["-map", "1:a?", "-c:a", "aac" if mp4 else "flac", *(["-b:a", "192k"] if mp4 else [])]
    else:
        cmd += ["-an"]
    if mp4:
        cmd += ["-movflags", "+faststart"]
    cmd += ["-f", container.format, out]
    _run_ffmpeg(cmd, "frame-exact clip encode")


def smart_cut(
    path: str | os.PathLike[str],
    start_frame: int,
    end_frame: int,
    out_path: str | os.PathLike[str],
    *,
    rate: mediatime.Rate | None = None,
    probe: media.Probe | None = None,
    container: StreamContainer | None = None,
    crf: int = 16,
) -> SmartCutPlan:
    """Cut `[start_frame, end_frame)` of `path` frame-exactly to `out_path`, stream-copying all complete middle GOPs
    and re-encoding only partial leading/trailing GOPs (falling back to a full frame-exact re-encode if needed)."""
    src = os.fspath(path)
    dst = os.fspath(out_path)
    info = probe if probe is not None else media.probe(src)
    video = info.video
    if video is None:
        raise ValueError(f"{os.path.basename(src)} has no video stream")
    fps_rate = rate if rate is not None else _rate_of(info)
    chosen = container or stream_container(info)
    mp4 = chosen.format == "mp4"
    codec = video.codec or ""
    video_start = _stream_start_time(video)
    fmt_start = _format_start_time(info)
    # Input-side `-ss` in ffmpeg is relative to the container's `format.start_time` (not 0), so normalize seeks against
    # `format.start_time` while still subtracting `video_start` when indexing packet timestamps.
    seek_origin = max(Fraction(0), video_start - fmt_start)

    kf_times = _probe_keyframes(src, fps_rate, start_time=video_start) if codec in SMART_CUT_ENCODERS else {}
    plan = plan_smart_cut(
        start_frame,
        end_frame,
        keyframe_frames=sorted(kf_times),
        total_frames=video.frames,
        codec=codec,
        rate=fps_rate,
    )

    if plan.mode == "reencode":
        _full_reencode(src, dst, start_frame, end_frame, fps_rate, seek_origin, info, video, codec, crf, chosen)
        return plan

    ext = chosen.ext
    a_seek = seek_origin + fps_rate.time_of(start_frame)
    a_dur = fps_rate.time_of(end_frame - start_frame)
    has_audio = info.audio is not None

    with tempfile.TemporaryDirectory(prefix="strata-smartcut-") as tmp:
        segments: list[str] = []
        try:
            if plan.head is not None:
                seg = os.path.join(tmp, f"head.{ext}")
                _encode_video_segment(
                    src, seg, plan.head[0], plan.head[1], fps_rate, seek_origin, video, codec, crf, mp4=mp4
                )
                segments.append(seg)
            if plan.middle is not None:
                seg = os.path.join(tmp, f"mid.{ext}")
                abs_kf = kf_times.get(plan.middle[0])
                rel_kf = max(Fraction(0), abs_kf - fmt_start) if abs_kf is not None else None
                _copy_video_segment(
                    src,
                    seg,
                    plan.middle[0],
                    plan.middle[1],
                    fps_rate,
                    seek_origin,
                    keyframe_time=rel_kf,
                    timescale=_timescale_of(video) if mp4 else None,
                )
                segments.append(seg)
            if plan.tail is not None:
                seg = os.path.join(tmp, f"tail.{ext}")
                _encode_video_segment(
                    src, seg, plan.tail[0], plan.tail[1], fps_rate, seek_origin, video, codec, crf, mp4=mp4
                )
                segments.append(seg)

            cmd = [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-y"]
            if len(segments) == 1:
                cmd += ["-i", segments[0]]
            else:
                list_path = os.path.join(tmp, "concat.txt")
                with open(list_path, "w", encoding="utf-8") as f:
                    for seg in segments:
                        escaped = seg.replace("'", "'\\''")
                        f.write(f"file '{escaped}'\n")
                cmd += ["-f", "concat", "-safe", "0", "-i", list_path]

            if has_audio:
                if a_seek > 0:
                    cmd += ["-ss", f"{float(a_seek):.6f}"]
                cmd += ["-t", f"{float(a_dur):.6f}", "-i", src]
                cmd += ["-map", "0:v:0", "-map", "1:a?", "-c:v", "copy"]
                if mp4:
                    cmd += ["-c:a", "aac", "-b:a", "192k"]
                else:
                    cmd += ["-c:a", "flac"]
            else:
                cmd += ["-map", "0:v:0", "-an", "-c:v", "copy"]
            if mp4:
                cmd += ["-movflags", "+faststart"]
            cmd += ["-f", chosen.format, dst]
            _run_ffmpeg(cmd, "smart-cut mux")
        except media.MediaError:
            _full_reencode(src, dst, start_frame, end_frame, fps_rate, seek_origin, info, video, codec, crf, chosen)
            return SmartCutPlan(
                mode="reencode",
                start_frame=start_frame,
                end_frame=end_frame,
                rate=fps_rate,
                head=(start_frame, end_frame),
            )
    return plan


class _TempFileChunks(Iterator[bytes]):
    """Streams a temporary file in chunks and removes its parent temp directory on EOF or `close()`."""

    def __init__(self, tmp_dir: tempfile.TemporaryDirectory[str], file_path: str, chunk_size: int) -> None:
        self._closed = True
        self._tmp = tmp_dir
        self._chunk_size = chunk_size
        self._fp = open(file_path, "rb")  # noqa: SIM115 - closed on EOF or close()
        self._closed = False

    def __iter__(self) -> _TempFileChunks:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        chunk = self._fp.read(self._chunk_size)
        if chunk:
            return chunk
        self.close()
        raise StopIteration

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._fp.close()
        finally:
            self._tmp.cleanup()

    def __del__(self) -> None:
        self.close()


def stream_smart_cut(
    path: str | os.PathLike[str],
    start_frame: int,
    end_frame: int,
    *,
    rate: mediatime.Rate | None = None,
    probe: media.Probe | None = None,
    container: StreamContainer | None = None,
    crf: int = 16,
    chunk_size: int = STREAM_CHUNK_BYTES,
) -> tuple[StreamContainer, Iterator[bytes]]:
    """Produce a frame-exact smart-cut of `[start_frame, end_frame)` and stream its bytes, cleaning up the temporary
    file when the iterator completes or is closed."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    info = probe if probe is not None else media.probe(path)
    chosen = container or stream_container(info)
    tmp_dir = tempfile.TemporaryDirectory(prefix="strata-smartcut-stream-")
    out_path = os.path.join(tmp_dir.name, f"clip.{chosen.ext}")
    try:
        smart_cut(path, start_frame, end_frame, out_path, rate=rate, probe=info, container=chosen, crf=crf)
        return chosen, _TempFileChunks(tmp_dir, out_path, chunk_size)
    except Exception:
        tmp_dir.cleanup()
        raise
