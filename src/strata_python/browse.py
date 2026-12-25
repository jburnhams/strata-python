"""A folder in the browser: list it, download, view, play and add to it, and never change what is there.

`add_browser(app, "/api/files", root)` gives an app these routes (paths are relative to `root`, `/`-separated):

    GET  P?path=                       the folder's entries
    GET  P/raw/{path}[?download=true]  the file, with ranges; shown in place only for types a browser cannot run
    PUT  P/raw/{path}                  add a file (the body); an existing name is kept, the new one is "name (2).ext"
    POST P/folder?path=                add a folder
    GET  P/info?path=                  what it is and how to show it
    GET  P/thumb/{path}?px=            a small picture of an image or video
    GET  P/image/{path}                a JPEG of a picture a browser cannot show (HEIC, TIFF, camera raw)
    GET  P/pdf/{path}                  a PDF of an office document (needs LibreOffice)
    GET  P/contents?path=              the names inside a zip or tar
    GET  P/subtitles/{path}            an .srt or .vtt beside a video, as WebVTT
    GET  P/hls/{token}/...             the file as adaptive HLS (`streaming.OnDemandHls`)

Nothing here opens a file of `root` for writing, renames one or deletes one: an upload is written to a hidden
temporary file of its own and linked to a name that does not exist yet. Names starting with `.` are neither shown nor
served, and a link that leaves `root` is refused. The app's proxy must have authenticated the request; the two writing
routes also need the header `X-Upload: 1`, which another site's page cannot send without a CORS preflight.

Pictures need the `[images]` extra. ffmpeg, ffprobe and (for office documents) `soffice` are used when present."""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import mimetypes
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import zipfile
from collections.abc import Callable
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from strata_python import media, streaming
from strata_python.files import inside, stat_key, write_bytes_atomic
from strata_python.web import content_disposition

Kind = Literal["folder", "image", "video", "audio", "pdf", "office", "text", "archive", "other"]

_KINDS: dict[Kind, str] = {
    "image": "jpg jpeg png gif webp avif svg bmp ico heic heif tif tiff jxl dng cr2 cr3 nef arw orf rw2 raf",
    "video": "mp4 m4v mov mkv webm avi wmv flv mpg mpeg mts m2ts ts 3gp vob ogv",
    "audio": "mp3 m4a aac flac ogg oga opus wav wma aif aiff amr 3ga caf m4b mka",
    "pdf": "pdf",
    "office": "doc docx xls xlsx ppt pptx odt ods odp rtf",
    "text": "txt md markdown csv tsv json jsonl xml yaml yml toml ini cfg conf log srt vtt vcf ics gpx kml py js jsx ts tsx css html htm sh bat ps1 c h cpp hpp java go rs rb php sql r tex nfo plist xsl",
    "archive": "zip jar apk tar tgz gz bz2 xz",
}
EXTENSION_KINDS: dict[str, Kind] = {ext: kind for kind, exts in _KINDS.items() for ext in exts.split()}
# what an <img> shows as it is; everything else in "image" is converted
WEB_IMAGES = frozenset(["jpg", "jpeg", "png", "gif", "webp", "avif", "svg", "bmp", "ico"])
_MIME = {
    "m4v": "video/mp4",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
    "m4a": "audio/mp4",
    "m4b": "audio/mp4",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "heic": "image/heic",
    "webp": "image/webp",
    "avif": "image/avif",
}
MAX_LISTED = 2000  # names listed from inside an archive
SPARE_BYTES = 2 * 10**9  # an upload must leave this much free


class Entry(BaseModel):
    name: str
    path: str
    kind: Kind
    size: int | None  # None for a folder
    modified: float  # seconds since 1970


class Listing(BaseModel):
    path: str
    entries: list[Entry]


class Added(BaseModel):
    name: str
    path: str


class Member(BaseModel):
    name: str
    size: int


class Contents(BaseModel):
    members: list[Member]
    total: int  # how many there are, when more than are listed


class Stream(BaseModel):
    """How to play a video or sound file converted: `url` is the multivariant playlist, relative to the routes' prefix."""

    url: str
    duration: float
    width: int
    height: int
    video: str | None
    audio: str | None
    hdr: bool
    bit_rate: int | None
    qualities: list[str]
    direct: bool  # whether most browsers play the file as it is


class Subtitle(BaseModel):
    label: str
    path: str


class Info(Entry):
    mime: str
    stream: Stream | None = None
    subtitles: list[Subtitle] = []
    problem: str = ""  # why it cannot be converted, when it cannot


def extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def kind_of(name: str) -> Kind:
    return EXTENSION_KINDS.get(extension(name), "other")


def mime_of(name: str) -> str:
    return _MIME.get(extension(name)) or mimetypes.guess_type(name)[0] or "application/octet-stream"


def resolve(root: str, path: str) -> str:
    """The absolute path for `path` under `root`. 404 for a hidden name, ValueError for one that leaves it."""
    parts = [p for p in path.split("/") if p]
    if any(p.startswith(".") for p in parts) or "\0" in path:
        raise HTTPException(404, "no such file")
    return inside(root, "/".join(parts))


def _file(root: str, path: str) -> str:
    full = resolve(root, path)
    if not os.path.isfile(full):
        raise HTTPException(404, "no such file")
    return full


def _folder(root: str, path: str) -> str:
    full = resolve(root, path)
    if not os.path.isdir(full):
        raise HTTPException(404, "no such folder")
    return full


def _entry(root: str, path: str, full: str, st: os.stat_result) -> Entry:
    folder = os.path.isdir(full)
    name = path.rsplit("/", 1)[-1]
    return Entry(
        name=name,
        path=path,
        kind="folder" if folder else kind_of(name),
        size=None if folder else st.st_size,
        modified=st.st_mtime,
    )


def listing(root: str, path: str = "") -> Listing:
    """Folders first, then files, each by name."""
    path = "/".join(p for p in path.split("/") if p)
    folder = _folder(root, path)
    entries: list[Entry] = []
    with os.scandir(folder) as found:
        for e in found:
            if e.name.startswith("."):
                continue
            relative = f"{path}/{e.name}" if path else e.name
            try:
                full = inside(root, relative) if e.is_symlink() else e.path
                entries.append(_entry(root, relative, full, e.stat()))
            except (OSError, ValueError):
                continue  # a link that leaves the folder or goes nowhere, or a file gone since
    entries.sort(key=lambda x: (x.kind != "folder", x.name.casefold()))
    return Listing(path=path, entries=entries)


def numbered(name: str, n: int) -> str:
    """`name` as it is for 1, then "name (2).ext"."""
    if n < 2:
        return name
    stem, dot, ext = name.rpartition(".")
    return f"{stem} ({n}).{ext}" if dot and stem else f"{name} ({n})"


def clean_name(name: str) -> str:
    """A new file or folder's name: one component, not hidden, short enough for any filesystem."""
    name = name.strip()
    if not name or name.startswith(".") or any(c in name for c in "/\\\0") or len(name.encode()) > 240:
        raise HTTPException(400, f"{name!r} cannot be a file name")
    return name


def keep_both(temp: str, folder: str, name: str) -> str:
    """Give the finished upload at `temp` a name in `folder` that nothing has, and return that name. A hard link
    fails when the name exists, so two uploads (or a copy arriving over a share) cannot replace one another."""
    for n in range(1, 1000):
        chosen = numbered(name, n)
        target = os.path.join(folder, chosen)
        try:
            os.link(temp, target)
        except FileExistsError:
            continue
        except OSError:  # a filesystem without hard links: create the name exclusively, then fill it
            try:
                out = open(target, "xb")  # noqa: SIM115 -- closed below; only a file made here may be removed
            except FileExistsError:
                continue
            try:
                with out, open(temp, "rb") as src:
                    shutil.copyfileobj(src, out)
            except BaseException:
                os.unlink(target)  # our own half-written copy
                raise
        os.unlink(temp)  # our own temporary file
        return chosen
    raise HTTPException(409, f"there are too many files called {name!r}")


def archive_contents(path: str, limit: int = MAX_LISTED) -> Contents:
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                files = [Member(name=i.filename, size=i.file_size) for i in z.infolist() if not i.is_dir()]
            return Contents(members=files[:limit], total=len(files))
        members: list[Member] = []
        total = 0
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile():
                    total += 1
                    if total <= limit:
                        members.append(Member(name=m.name, size=m.size))
        return Contents(members=members, total=total)
    except (OSError, tarfile.TarError, zipfile.BadZipFile, EOFError) as e:
        raise HTTPException(415, f"this archive cannot be read: {e}") from None


def to_vtt(data: bytes) -> str:
    """SubRip (or WebVTT already) as WebVTT."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf8", "replace")
    text = text.replace("\r\n", "\n")
    if text.startswith("WEBVTT"):
        return text
    lines = [line.replace(",", ".") if "-->" in line else line for line in text.split("\n")]
    return "WEBVTT\n\n" + "\n".join(lines)


def subtitles_beside(root: str, path: str) -> list[Subtitle]:
    """`film.srt`, `film.en.srt` and the like next to `film.mkv`."""
    folder, _, name = path.rpartition("/")
    stem = name.rsplit(".", 1)[0]
    out: list[Subtitle] = []
    for other in sorted(os.listdir(resolve(root, folder))):
        if extension(other) not in ("srt", "vtt"):
            continue
        base = other.rsplit(".", 1)[0]
        if base == stem or base.startswith(stem + "."):
            label = base[len(stem) + 1 :] or "Subtitles"
            out.append(Subtitle(label=label, path=f"{folder}/{other}" if folder else other))
    return out


def token_of(path: str) -> str:
    """A path as one URL segment, so a playlist's relative names resolve under it."""
    return base64.urlsafe_b64encode(path.encode("utf8", "surrogateescape")).decode().rstrip("=")


def path_of(token: str) -> str:
    try:
        return base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf8", "surrogateescape")
    except ValueError:
        raise HTTPException(404, "no such file") from None


_office_lock = threading.Lock()  # two LibreOffice runs sharing a profile refuse each other


def office_pdf(path: str, cache_dir: str, program: str = "soffice") -> str:
    """The PDF LibreOffice makes of an office document, made once per version of the file."""
    out = os.path.join(cache_dir, stat_key(path) + ".pdf")
    with _office_lock:
        if os.path.exists(out):
            return out
        found = shutil.which(program)
        if not found:
            raise HTTPException(415, "LibreOffice is not installed, so this cannot be shown: download it instead")
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            profile = "file://" + quote(os.path.join(tmp, "profile"))
            args = [found, f"-env:UserInstallation={profile}", "--headless", "--convert-to", "pdf", "--outdir", tmp]
            try:
                subprocess.run([*args, path], capture_output=True, timeout=120, check=True)  # noqa: S603
                made = next(n for n in os.listdir(tmp) if n.endswith(".pdf"))
            except (OSError, subprocess.SubprocessError, StopIteration):
                raise HTTPException(415, "this document could not be converted: download it instead") from None
            with open(os.path.join(tmp, made), "rb") as f:
                write_bytes_atomic(out, f.read())
    return out


def _video_frame(path: str, px: int) -> bytes:
    """A JPEG from a little way into a video."""
    out: list[bytes] = []
    for seek in (["-ss", "1"], []):  # a video under a second long has nothing at 1 s
        out.clear()
        extra = [*streaming.INPUT_GUARD, *seek, "-i", path, "-frames:v", "1", "-vf", f"scale='min({px},iw)':-2"]
        try:
            media.ffmpeg([*extra, "-f", "image2", "-c:v", "mjpeg", "-"], sink=out.append, timeout=60)
        except media.MediaError:
            if not seek:
                raise
            continue
        if out:
            return b"".join(out)
    raise media.MediaError("no frame")


def thumbnail(path: str, px: int, cache_dir: str) -> str:
    """The cached JPEG for an image or video."""
    if kind_of(path) == "video":
        out = os.path.join(cache_dir, stat_key(path, px, "frame") + ".jpg")
        if not os.path.exists(out):
            write_bytes_atomic(out, _video_frame(path, px))
        return out
    from strata_python import images  # the [images] extra

    return images.thumbnail(path, px, cache_dir=cache_dir)


_SAFE_INLINE = ("image/", "audio/", "video/", "application/pdf")


def file_response(path: str, *, download: bool) -> FileResponse:
    """The file with ranges. Anything a browser could run as a page of this site (HTML, XML, SVG opened by itself) is
    a download, plain text, or sandboxed."""
    name = os.path.basename(path)
    mime = mime_of(name)
    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-cache"}
    if kind_of(name) == "text":
        mime = "text/plain; charset=utf-8"
    elif mime == "image/svg+xml":
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'"
    elif not mime.startswith(_SAFE_INLINE):
        download = True
    if download:
        mime = "application/octet-stream"
        headers["Content-Disposition"] = content_disposition(name) + f"; filename*=UTF-8''{quote(name, safe='')}"
    return FileResponse(path, media_type=mime, headers=headers)


def add_browser(
    app: FastAPI,
    prefix: str,
    root: Callable[[], str],
    *,
    cache_dir: str | os.PathLike[str],
    hls: streaming.OnDemandHls | None = None,
) -> streaming.OnDemandHls:
    """Add the routes above under `prefix`. `root()` is the folder, asked on every request, so a setting changed while
    the server runs takes effect; an empty answer is 404. Call before `web.add_web`. Returns the HLS maker, so the
    app can `close()` it on shutdown."""
    cache = os.fspath(cache_dir)
    streams = hls or streaming.OnDemandHls(os.path.join(cache, "hls"))

    atexit.register(streams.close)  # no ffmpeg outlives the server

    def base() -> str:
        folder = root()
        if not folder or not os.path.isdir(folder):
            raise HTTPException(404, "no folder is shared")
        return folder

    def writer(request: Request) -> None:
        if request.headers.get("x-upload") != "1":
            raise HTTPException(403, "uploads need the X-Upload header")

    @app.get(prefix)
    def get_listing(path: str = "") -> Listing:  # pyright: ignore[reportUnusedFunction]
        return listing(base(), path)

    @app.get(prefix + "/raw/{path:path}", response_class=FileResponse)
    def get_raw(path: str, download: bool = False) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        return file_response(_file(base(), path), download=download)

    @app.put(prefix + "/raw/{path:path}", status_code=201)
    async def put_raw(path: str, request: Request) -> Added:  # pyright: ignore[reportUnusedFunction]
        writer(request)
        folder_path, _, name = path.strip("/").rpartition("/")
        name = clean_name(name)
        folder = _folder(base(), folder_path)
        length = int(request.headers.get("content-length") or 0)
        if length + SPARE_BYTES > shutil.disk_usage(folder).free:
            raise HTTPException(507, "there is not enough space for this file")
        handle, temp = tempfile.mkstemp(prefix=".upload-", dir=folder)
        try:
            with os.fdopen(handle, "wb") as out:
                async for chunk in request.stream():
                    await asyncio.to_thread(out.write, chunk)
            if length and os.path.getsize(temp) != length:
                raise HTTPException(400, "the upload stopped early")
            os.chmod(temp, 0o644)
            chosen = await asyncio.to_thread(keep_both, temp, folder, name)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temp)
        return Added(name=chosen, path=f"{folder_path}/{chosen}" if folder_path else chosen)

    @app.post(prefix + "/folder", status_code=201)
    def post_folder(path: str, request: Request) -> Added:  # pyright: ignore[reportUnusedFunction]
        writer(request)
        parent_path, _, name = path.strip("/").rpartition("/")
        name = clean_name(name)
        try:
            os.mkdir(os.path.join(_folder(base(), parent_path), name))
        except FileExistsError:
            raise HTTPException(409, f"{name!r} is already there") from None
        return Added(name=name, path=f"{parent_path}/{name}" if parent_path else name)

    @app.get(prefix + "/info")
    def get_info(path: str) -> Info:  # pyright: ignore[reportUnusedFunction]
        folder = base()
        path = "/".join(p for p in path.split("/") if p)
        full = _file(folder, path)
        entry = _entry(folder, path, full, os.stat(full))
        info = Info(**entry.model_dump(), mime=mime_of(entry.name))
        if entry.kind not in ("video", "audio"):
            return info
        if entry.kind == "video":
            info.subtitles = subtitles_beside(folder, path)
        try:
            s = streams.source(full)
        except media.MediaError as e:
            info.problem = str(e)
            return info
        ext = extension(entry.name)
        direct = (
            ext in ("mp4", "m4v", "mov", "webm")
            and s.video in ("h264", "vp8", "vp9", "av1")
            and s.audio in (None, "aac", "mp3", "opus", "vorbis")
        ) or (s.video is None and ext in ("mp3", "m4a", "m4b", "aac", "flac", "ogg", "oga", "opus", "wav"))
        info.stream = Stream(
            url=f"hls/{token_of(path)}/master.m3u8",
            duration=s.duration,
            width=s.width,
            height=s.height,
            video=s.video,
            audio=s.audio,
            hdr=s.hdr,
            bit_rate=s.bit_rate,
            qualities=[r.name for r in streaming.renditions(s)],
            direct=direct,
        )
        return info

    def source(token: str) -> streaming.Source:
        try:
            return streams.source(_file(base(), path_of(token)))
        except media.MediaError as e:
            raise HTTPException(415, str(e)) from None

    playlist = {"Cache-Control": "private, no-cache"}

    @app.get(prefix + "/hls/{token}/master.m3u8", include_in_schema=False)
    def get_master(token: str) -> Response:  # pyright: ignore[reportUnusedFunction]
        text = streaming.master_playlist(source(token))
        return Response(text, media_type="application/vnd.apple.mpegurl", headers=playlist)

    @app.get(prefix + "/hls/{token}/{rendition}/index.m3u8", include_in_schema=False)
    def get_playlist(token: str, rendition: str) -> Response:  # pyright: ignore[reportUnusedFunction]
        found = source(token)
        if rendition not in [r.name for r in streaming.renditions(found)]:
            raise HTTPException(404, "no such quality")
        return Response(streaming.media_playlist(found), media_type="application/vnd.apple.mpegurl", headers=playlist)

    @app.get(prefix + "/hls/{token}/{rendition}/seg_{index}.ts", include_in_schema=False)
    def get_segment(token: str, rendition: str, index: int) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        try:
            made = streams.segment(source(token), rendition, index)
        except KeyError:
            raise HTTPException(404, "no such segment") from None
        except streaming.StreamError as e:
            raise HTTPException(503, str(e)) from None
        return FileResponse(made, media_type="video/mp2t", headers={"Cache-Control": "private, max-age=3600"})

    @app.get(prefix + "/thumb/{path:path}", response_class=FileResponse)
    def get_thumb(path: str, px: int = 320) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        full = _file(base(), path)
        if kind_of(full) not in ("image", "video") or extension(full) == "svg":
            raise HTTPException(404, "no picture of this")
        try:
            made = thumbnail(full, max(32, min(px, 1024)), os.path.join(cache, "thumbs"))
        except (OSError, ImportError, ValueError, media.MediaError):
            raise HTTPException(404, "no picture of this") from None
        return FileResponse(made, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get(prefix + "/image/{path:path}", response_class=FileResponse)
    def get_image(path: str) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        full = _file(base(), path)
        try:
            made = thumbnail(full, 3200, os.path.join(cache, "images"))
        except (OSError, ImportError, ValueError, media.MediaError):
            raise HTTPException(415, "this picture cannot be read: download it instead") from None
        return FileResponse(made, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get(prefix + "/pdf/{path:path}", response_class=FileResponse)
    def get_pdf(path: str) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        full = _file(base(), path)
        if kind_of(full) != "office":
            raise HTTPException(404, "not an office document")
        made = office_pdf(full, os.path.join(cache, "pdf"))
        return FileResponse(made, media_type="application/pdf", headers={"Cache-Control": "private, no-cache"})

    @app.get(prefix + "/contents")
    def get_contents(path: str) -> Contents:  # pyright: ignore[reportUnusedFunction]
        return archive_contents(_file(base(), path))

    @app.get(prefix + "/subtitles/{path:path}", include_in_schema=False)
    def get_subtitles(path: str) -> Response:  # pyright: ignore[reportUnusedFunction]
        full = _file(base(), path)
        if extension(full) not in ("srt", "vtt") or os.path.getsize(full) > 10 * 10**6:
            raise HTTPException(404, "not subtitles")
        with open(full, "rb") as f:
            text = to_vtt(f.read())
        return Response(text, media_type="text/vtt; charset=utf-8", headers=playlist)

    return streams
