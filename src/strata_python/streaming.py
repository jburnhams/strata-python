"""Video turned into HLS with ffmpeg: the pieces tubes and the file browser share, and on-demand adaptive streaming.

Two ways of making HLS are wanted:

- **While it downloads or converts, from the start** (tubes): one ffmpeg run writes a growing `event` playlist.
  `event_hls_args()` is its output side; `video_filters()` scales it and tone-maps HDR.
- **Any part, at any quality, of a file already on disk** (`OnDemandHls`): a 4K film on a slow link. The playlists are
  written at once from the file's length (`master_playlist`, `media_playlist`), so the player can seek anywhere and
  switch quality with the bandwidth, and nothing is converted until a segment is asked for. A segment starts an ffmpeg
  at that point, which runs on ahead of playback; one that gets far ahead, or that nobody has asked anything of for a
  while, is stopped. Every rendition cuts at the same 4 s marks (forced key frames), so switching is seamless.

NVENC is used when it works (`hwenc`), else x264. Standard library only; ffmpeg and ffprobe are found by `media`.

    hls = OnDemandHls(cache_dir, limit_bytes=20 * 10**9)
    source = hls.source(path)                       # probed once per file version
    master_playlist(source)                         # text/vnd.apple.mpegurl
    media_playlist(source)                          # the same for every rendition
    hls.segment(source, "720p", 12)                 # the segment's path, made if need be
    hls.close()                                     # stops every ffmpeg
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, cast

from strata_python import hwenc, media, oslib
from strata_python.files import stat_key

SEGMENT_SECONDS = 4
AUDIO_ONLY = "audio"
# What ffmpeg may open for a source: local files only, in a container that cannot point at another file (an .mp4 that is
# really a playlist would otherwise read whatever it names).
INPUT_GUARD = [
    "-protocol_whitelist",
    "file,pipe",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,flv,asf,ogg,mp3,aac,flac,wav,aiff,amr,caf,ac3,dts,h264,hevc,m4v,wv,ape",
]


# -- shared with a growing (`event`) conversion ------------------------------------------------------------------------


def event_hls_args(playlist: str = "index.m3u8", seconds: int = SEGMENT_SECONDS) -> list[str]:
    """The output side of an ffmpeg that writes a growing fMP4 HLS playlist in its working folder: `init.mp4`,
    `seg_00000.m4s` and on, each written whole before it is listed."""
    return [
        "-f",
        "hls",
        "-hls_time",
        str(seconds),
        "-hls_segment_type",
        "fmp4",
        "-hls_playlist_type",
        "event",
        "-hls_flags",
        "independent_segments+temp_file",
        "-hls_fmp4_init_filename",
        "init.mp4",
        "-hls_segment_filename",
        "seg_%05d.m4s",
        playlist,
    ]


def video_filters(max_side: int, *, hdr: bool = False) -> str:
    """The `-vf` chain that brings a picture's short side down to `max_side` (never up; a portrait video is measured
    across) as 8-bit 4:2:0, an HDR one tone-mapped to SDR."""
    s = int(max_side)
    w = f"'if(gt(iw,ih),-2,min(iw,{s}))'"
    h = f"'if(gt(iw,ih),min(ih,{s}),-2)'"
    if not hdr:
        return f"scale=w={w}:h={h},format=yuv420p"
    return (
        f"zscale=w={w}:h={h}:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
        "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
    )


# -- the ladder -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rendition:
    """One quality: `side` is the picture's short side (1080 for 1080p), 0 for sound alone."""

    name: str
    side: int
    video_kbps: int
    audio_kbps: int


LADDER = (
    Rendition("2160p", 2160, 18_000, 192),
    Rendition("1440p", 1440, 10_000, 192),
    Rendition("1080p", 1080, 5_500, 160),
    Rendition("720p", 720, 2_800, 128),
    Rendition("480p", 480, 1_300, 128),
    Rendition("360p", 360, 700, 96),
    Rendition("240p", 240, 350, 64),
)


@dataclass(frozen=True)
class Source:
    """A file as far as streaming it needs to know. `key` changes when the file does."""

    path: str
    key: str
    duration: float
    width: int
    height: int
    video: str | None
    audio: str | None
    hdr: bool
    bit_rate: int | None
    format: str = ""

    @property
    def side(self) -> int:
        return min(self.width, self.height)


def read_source(path: str) -> Source:
    """Probe `path`. MediaError when ffprobe cannot read it or it holds neither picture nor sound of a known length."""
    info = media.probe(path)
    v = next((s for s in info.streams if s.kind == "video" and not _is_cover(s)), None)
    a = info.audio
    if not info.duration or not (v or a):
        raise media.MediaError(f"{os.path.basename(path)!r} has no video or sound that can be played")
    width, height = (v.width or 0, v.height or 0) if v else (0, 0)
    if v and _quarter_turned(v):
        width, height = height, width
    transfer = str(v.raw.get("color_transfer", "")) if v else ""
    return Source(
        path=path,
        key=stat_key(path),
        duration=info.duration,
        width=width,
        height=height,
        video=v.codec if v and width and height else None,
        audio=a.codec if a else None,
        hdr=transfer in ("smpte2084", "arib-std-b67"),
        bit_rate=info.bit_rate,
        format=info.format,
    )


def _is_cover(stream: media.Stream) -> bool:
    """A picture attached to a sound file (album art) is listed as a video stream."""
    disposition = cast("media.Json", stream.raw.get("disposition") or {})
    return bool(disposition.get("attached_pic"))


def _quarter_turned(stream: media.Stream) -> bool:
    for side in cast("list[media.Json]", stream.raw.get("side_data_list") or []):
        if "rotation" in side:
            return int(side["rotation"]) % 180 != 0
    return int(stream.tags.get("rotate", "0") or 0) % 180 != 0


def renditions(source: Source) -> list[Rendition]:
    """The qualities offered for `source`: every rung no larger than it (a source between rungs gets the next one up,
    which is not enlarged), or sound alone."""
    if source.video is None:
        return [Rendition(AUDIO_ONLY, 0, 0, 160)]
    out: list[Rendition] = []
    for i, r in enumerate(LADDER):
        smaller = LADDER[i + 1].side if i + 1 < len(LADDER) else 0
        if r.side <= source.side or (smaller < source.side and not out):
            out.append(r)
    return out or [LADDER[-1]]


def _size(source: Source, side: int) -> tuple[int, int]:
    scale = min(1.0, side / source.side)
    return (round(source.width * scale / 2) * 2, round(source.height * scale / 2) * 2)


def master_playlist(source: Source, start: str = "720p") -> str:
    """The multivariant playlist. `start` is listed first, which is where hls.js begins before it has measured the link."""
    offered = renditions(source)
    offered.sort(key=lambda r: (r.name != start, -r.side))
    lines = ["#EXTM3U", "#EXT-X-VERSION:3", "#EXT-X-INDEPENDENT-SEGMENTS"]
    for r in offered:
        bits = f"BANDWIDTH={(r.video_kbps * 12 // 10 + r.audio_kbps) * 1000}"
        if r.side:
            w, h = _size(source, r.side)
            bits += f",RESOLUTION={w}x{h}"
        lines += [f'#EXT-X-STREAM-INF:{bits},NAME="{r.name}"', f"{r.name}/index.m3u8"]
    return "\n".join(lines) + "\n"


def segment_count(source: Source) -> int:
    # a tail shorter than a frame or two would be listed but never written
    return max(1, math.ceil((source.duration - 0.1) / SEGMENT_SECONDS))


def media_playlist(source: Source) -> str:
    """The whole film's segments, listed before any exists."""
    n = segment_count(source)
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{SEGMENT_SECONDS + 1}",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-INDEPENDENT-SEGMENTS",
    ]
    for i in range(n):
        length = SEGMENT_SECONDS if i < n - 1 else max(0.1, source.duration - SEGMENT_SECONDS * (n - 1))
        lines += [f"#EXTINF:{length:.3f},", f"seg_{i:05d}.ts"]
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


def segment_command(source: Source, rendition: Rendition, first: int, encoder: str | None) -> list[str]:
    """ffmpeg converting `source` from segment `first` to the end, MPEG-TS segments into its working folder.
    `encoder` is a hardware H.264 encoder's name, or None for x264."""
    start = first * SEGMENT_SECONDS
    nvenc = bool(encoder and encoder.endswith("nvenc"))
    cmd = [media.tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if nvenc and rendition.side:
        cmd += ["-hwaccel", "cuda"]  # decode on the card too; frames come back for the filters, rotation included
    cmd += [*INPUT_GUARD, "-ss", str(start), "-i", source.path]
    if rendition.side:
        rate = rendition.video_kbps
        cmd += ["-map", "0:V:0", "-vf", video_filters(rendition.side, hdr=source.hdr)]
        if encoder is None:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-sc_threshold", "0"]
        elif nvenc:
            cmd += ["-c:v", encoder, "-preset", "p4", "-rc", "vbr", "-forced-idr", "1"]
        else:
            cmd += ["-c:v", encoder]
        cmd += [
            "-profile:v",
            "high",
            "-b:v",
            f"{rate}k",
            "-maxrate",
            f"{rate * 12 // 10}k",
            "-bufsize",
            f"{rate * 2}k",
            "-force_key_frames",
            f"expr:gte(t,n_forced*{SEGMENT_SECONDS})",
        ]
    if source.audio:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", f"{rendition.audio_kbps}k"]
    cmd += [
        "-sn",
        "-dn",
        "-output_ts_offset",
        str(start),
        "-muxdelay",
        "0",
        "-f",
        "hls",
        "-hls_time",
        str(SEGMENT_SECONDS),
        "-hls_segment_type",
        "mpegts",
        "-hls_list_size",
        "0",
        "-start_number",
        str(first),
        "-hls_flags",
        "independent_segments+temp_file",
        "-hls_segment_filename",
        "seg_%05d.ts",
        "made.m3u8",
    ]
    return cmd


# -- making segments as they are asked for --------------------------------------------------------------------------


class StreamError(RuntimeError):
    """A segment could not be made; the message ends with what ffmpeg said."""


class _Job:
    def __init__(self, proc: subprocess.Popen[bytes], folder: str, first: int, log: IO[bytes]) -> None:
        self.proc, self.folder, self.first, self.log = proc, folder, first, log
        self.next = first  # the first segment from `first` not yet seen on disk
        self.wanted = first  # the last segment asked for
        self.used = time.monotonic()

    def made(self) -> int:
        while os.path.exists(os.path.join(self.folder, f"seg_{self.next:05d}.ts")):
            self.next += 1
        return self.next

    def stop(self) -> None:
        if self.proc.poll() is None:
            oslib.kill_tree(self.proc.pid)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=5)
        self.log.close()


class OnDemandHls:
    """The running conversions and their cache, `cache_dir/<file version>/<rendition>/`. Safe to call from many
    request threads. At most `max_running` ffmpegs run (the least recently used makes way); one more than
    `ahead` segments past what was last asked for, or idle for `idle_s`, is stopped. The cache is kept under
    `limit_bytes` by dropping the files played longest ago."""

    def __init__(
        self,
        cache_dir: str | os.PathLike[str],
        *,
        limit_bytes: int = 20 * 10**9,
        max_running: int = 3,
        ahead: int = 10,
        idle_s: float = 60,
        wait_s: float = 60,
        encoder: str = "auto",
        hardware: Callable[[], str | None] = hwenc.hardware_h264,
    ) -> None:
        self.cache_dir = os.fspath(cache_dir)
        self.limit_bytes, self.max_running, self.ahead = limit_bytes, max_running, ahead
        self.idle_s, self.wait_s = idle_s, wait_s
        self._hardware = hardware if encoder == "auto" else lambda: None
        self._hardware_failed = False
        self._jobs: dict[str, _Job] = {}
        self._sources: dict[str, Source] = {}
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._watcher: threading.Thread | None = None

    def source(self, path: str) -> Source:
        key = stat_key(path)
        found = self._sources.get(key)
        if found is None:
            found = read_source(path)
            self._sources[key] = found
        return found

    def encoder(self) -> str | None:
        return None if self._hardware_failed else self._hardware()

    def segment(self, source: Source, rendition: str, index: int) -> str:
        """The path of segment `index`, waiting for it to be made. KeyError for a rendition or index not offered."""
        offered = {r.name: r for r in renditions(source)}
        chosen = offered[rendition]
        if not 0 <= index < segment_count(source):
            raise KeyError(index)
        folder = os.path.join(self.cache_dir, source.key, chosen.name)
        path = os.path.join(folder, f"seg_{index:05d}.ts")
        slot = f"{source.key}/{chosen.name}"
        deadline = time.monotonic() + self.wait_s
        while True:
            with self._lock:
                if self._closed.is_set():
                    raise StreamError("the server is stopping")
                job = self._jobs.get(slot)
                if job:
                    job.used, job.wanted = time.monotonic(), index
                if os.path.exists(path):
                    with contextlib.suppress(OSError):
                        os.utime(os.path.join(self.cache_dir, source.key))
                    return path
                # a job reaches a segment a little past where it is sooner than a new one starts up
                if job is None or job.proc.poll() is not None or not job.first <= index <= job.made() + 3:
                    if job is not None and job.proc.returncode not in (None, 0) and job.first == index:
                        self._failed(slot, job)  # raises unless there is something else to try
                    self._start(slot, source, chosen, index, folder)
            if time.monotonic() > deadline:
                raise StreamError(f"segment {index} was not ready in {self.wait_s:.0f} s")
            time.sleep(0.1)

    def _failed(self, slot: str, job: _Job) -> None:
        """A conversion died before its first segment: try software once if the card was in use, else say why."""
        job.stop()
        del self._jobs[slot]
        why = ""
        with contextlib.suppress(OSError), open(os.path.join(job.folder, "ffmpeg.log"), "rb") as f:
            why = f.read()[-600:].decode("utf8", "replace").strip()
        if self.encoder() is None:
            raise StreamError(f"ffmpeg could not convert this file: {why}")
        self._hardware_failed = True

    def _start(self, slot: str, source: Source, rendition: Rendition, first: int, folder: str) -> None:
        if old := self._jobs.pop(slot, None):
            old.stop()
        while len(self._jobs) >= self.max_running:
            self._jobs.pop(min(self._jobs, key=lambda k: self._jobs[k].used)).stop()
        self.evict(keep=source.key)
        os.makedirs(folder, exist_ok=True)
        log = open(os.path.join(folder, "ffmpeg.log"), "wb")  # noqa: SIM115  # closed when the job stops
        proc = subprocess.Popen(  # noqa: S603
            segment_command(source, rendition, first, self.encoder()),
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        self._jobs[slot] = _Job(proc, folder, first, log)
        if self._watcher is None:
            self._watcher = threading.Thread(target=self._watch, name="hls-watch", daemon=True)
            self._watcher.start()

    def _watch(self) -> None:
        while not self._closed.wait(0.5):
            self.reap()

    def reap(self) -> None:
        """Stop the conversions that are far enough ahead or that nobody wants."""
        with self._lock:
            for slot, job in list(self._jobs.items()):
                finished = job.proc.poll() == 0
                far = job.made() - job.wanted > self.ahead
                if finished or far or time.monotonic() - job.used > self.idle_s:
                    job.stop()
                    del self._jobs[slot]

    def running(self) -> list[str]:
        with self._lock:
            return sorted(self._jobs)

    def evict(self, keep: str = "") -> None:
        """Drop whole files' segments, those played longest ago first, until the cache fits."""
        try:
            entries = [e for e in os.scandir(self.cache_dir) if e.is_dir(follow_symlinks=False)]
        except OSError:
            return
        sizes: dict[str, int] = {}
        for e in entries:
            sizes[e.name] = sum(
                os.path.getsize(os.path.join(root, n))
                for root, _, names in os.walk(e.path)
                for n in names
                if os.path.exists(os.path.join(root, n))
            )
        total = sum(sizes.values())
        busy = {slot.split("/")[0] for slot in self._jobs} | {keep}
        for e in sorted(entries, key=lambda e: e.stat().st_mtime):
            if total <= self.limit_bytes:
                return
            if e.name not in busy:
                shutil.rmtree(e.path, ignore_errors=True)
                total -= sizes[e.name]

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            for job in self._jobs.values():
                job.stop()
            self._jobs.clear()
