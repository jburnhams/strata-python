"""Photo-back handwriting metadata normalization, filename formatting, and lossless PNG/EXIF embedding.

Shared across `strata-scan`, `strata-stills`, and any photo-archiving app that extracts handwritten captions/dates from
the back of physical prints (`strata-models` `photo-back-v1` preset) and attaches them to paired front/back exports.

Key guarantees:
- **Never guesses dates**: missing year, month, day, quarter, or season stay `None`. `quarter` and `season` are derived
  from `month` only when `month` is explicitly present; EXIF `DateTimeOriginal` is written only when `year`, `month`, and
  `day` are all known (partial dates go into PNG `Creation Time` and `strata:photo_back` JSON).
- **Adjacent front/back pairing**: `format_photo_filename` preserves the leading zero-padded position (`001_..._front.png`,
  `002_..._back.png`) so paired fronts and backs remain strictly adjacent in any directory listing.
- **Lossless round-trip**: `write_photo_with_metadata` embeds standard PNG text chunks (`Description`, `Creation Time`,
  `Keywords`, `Comment`, `strata:photo_back`) plus standard EXIF (`ImageDescription`, `UserComment`, and `DateTimeOriginal`
  when exact) without re-encoding lossily.
"""

from __future__ import annotations

import calendar
import contextlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

SEASONS = frozenset({"spring", "summer", "autumn", "winter"})
_SEASON_ALIASES: dict[str, str] = {
    "spring": "spring",
    "summer": "summer",
    "autumn": "autumn",
    "fall": "autumn",
    "winter": "winter",
}
_MONTH_ABBR = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH_SEASON = (
    "",
    "winter",
    "winter",
    "spring",
    "spring",
    "spring",
    "summer",
    "summer",
    "summer",
    "autumn",
    "autumn",
    "autumn",
    "winter",
)
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9]+")


@dataclass(frozen=True)
class PhotoDate:
    """Structured partial or complete date extracted from a photograph back. Never guesses missing parts."""

    year: int | None = None
    quarter: int | None = None
    season: str | None = None
    month: int | None = None
    day: int | None = None
    raw: str | None = None

    def has_any(self) -> bool:
        return any(v is not None for v in (self.year, self.quarter, self.season, self.month, self.day, self.raw))

    def iso_partial(self) -> str | None:
        """ISO-like partial date (`YYYY-MM-DD`, `YYYY-MM`, or `YYYY`) when `year` is known, else `None`."""
        if self.year is None:
            return None
        if self.month is not None and self.day is not None:
            return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"
        if self.month is not None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}"

    def exif_datetime(self) -> str | None:
        """Exact EXIF `YYYY:MM:DD 00:00:00` only when year, month, and day are all known (never fabricates 01)."""
        if self.year is not None and self.month is not None and self.day is not None:
            return f"{self.year:04d}:{self.month:02d}:{self.day:02d} 00:00:00"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "quarter": self.quarter,
            "season": self.season,
            "month": self.month,
            "day": self.day,
            "raw": self.raw,
        }


@dataclass(frozen=True)
class PhotoBackMeta:
    """Normalized handwriting/stamp metadata from the back of a scanned photograph."""

    transcription: str = ""
    date: PhotoDate = field(default_factory=PhotoDate)
    location: str | None = None
    people: tuple[str, ...] = ()
    notes: str | None = None

    def has_content(self) -> bool:
        return bool(self.transcription or self.date.has_any() or self.location or self.people or self.notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transcription": self.transcription,
            "date": self.date.to_dict(),
            "location": self.location,
            "people": list(self.people),
            "notes": self.notes,
        }


def _opt_int(val: Any, lo: int, hi: int) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if lo <= val <= hi else None
    if isinstance(val, str):
        s = val.strip()
        if s.isascii() and s.isdigit():
            n = int(s)
            return n if lo <= n <= hi else None
    return None


def _opt_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = " ".join(val.split()).strip()
    return s or None


def normalize_back_meta(raw: Mapping[str, Any] | PhotoBackMeta | None) -> PhotoBackMeta:
    """Validate and normalize raw `photo-back-v1` JSON into a `PhotoBackMeta`.

    Derives `quarter` and `season` from `month` only when `month` is explicitly present; never invents missing fields.
    Validates `day` against the calendar month length when both `year` and `month` (or `month`) are known.
    """
    if raw is None:
        return PhotoBackMeta()
    if isinstance(raw, PhotoBackMeta):
        return raw

    raw_trans = raw.get("transcription")
    if isinstance(raw_trans, str):
        lines = [" ".join(ln.split()) for ln in raw_trans.splitlines()]
        transcription = "\n".join(ln for ln in lines if ln).strip()
    else:
        transcription = ""

    raw_date = raw.get("date")
    d: Mapping[str, Any] = cast("Mapping[str, Any]", raw_date) if isinstance(raw_date, Mapping) else {}
    year = _opt_int(d.get("year"), 1800, 2100)
    month = _opt_int(d.get("month"), 1, 12)
    day = _opt_int(d.get("day"), 1, 31)
    if day is not None and month is not None:
        max_day = calendar.monthrange(year if year is not None else 2000, month)[1]
        if day > max_day:
            day = None

    quarter = _opt_int(d.get("quarter"), 1, 4)
    if quarter is None and month is not None:
        quarter = (month - 1) // 3 + 1

    raw_season = _opt_str(d.get("season"))
    season = _SEASON_ALIASES.get(raw_season.lower()) if raw_season else None
    if season is None and month is not None:
        season = _MONTH_SEASON[month]

    date_raw = _opt_str(d.get("raw"))
    date = PhotoDate(year=year, quarter=quarter, season=season, month=month, day=day, raw=date_raw)

    location = _opt_str(raw.get("location"))
    notes = _opt_str(raw.get("notes"))

    people_out: list[str] = []
    seen: set[str] = set()
    raw_people = raw.get("people")
    if isinstance(raw_people, (list, tuple)):
        for item in cast("list[Any] | tuple[Any, ...]", raw_people):
            name = _opt_str(item)
            if name and name.lower() not in seen:
                seen.add(name.lower())
                people_out.append(name)

    return PhotoBackMeta(
        transcription=transcription,
        date=date,
        location=location,
        people=tuple(people_out),
        notes=notes,
    )


def slugify_segment(text: str, *, max_len: int = 40) -> str:
    """Convert a metadata phrase into a clean ASCII filename segment (`'Meadow Park'` -> `'Meadow-Park'`)."""
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = _UNSAFE_RE.sub("-", norm).strip("-")
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip("-")


def format_date_slug(date: PhotoDate) -> str:
    """Format a sortable, non-guessing filename date slug from `PhotoDate` (or `""` when no date is known)."""
    if date.year is not None:
        if date.month is not None and date.day is not None:
            return f"{date.year:04d}-{date.month:02d}-{date.day:02d}"
        if date.month is not None:
            return f"{date.year:04d}-{date.month:02d}"
        if date.season is not None:
            return f"{date.year:04d}-{date.season}"
        if date.quarter is not None:
            return f"{date.year:04d}-Q{date.quarter}"
        return f"{date.year:04d}"
    if date.month is not None and date.day is not None:
        return f"{_MONTH_ABBR[date.month]}-{date.day:02d}"
    if date.month is not None:
        return _MONTH_ABBR[date.month]
    if date.season is not None:
        return date.season
    if date.quarter is not None:
        return f"Q{date.quarter}"
    return ""


def format_photo_filename(
    position: int,
    meta: PhotoBackMeta | Mapping[str, Any] | None = None,
    *,
    side: str | None = None,
    ext: str = ".png",
    max_len: int = 120,
    pad: int = 3,
) -> str:
    """Build a safe, descriptive, position-prefixed filename keeping paired fronts and backs adjacent.

    Pass a consistent `pad` across a batch (e.g. `max(3, len(str(max_position)))`) so multi-digit positions sort in
    numeric order. Raises `ValueError` if `max_len` cannot fit the required prefix and suffix.

    Examples:
        `001_1989-08_Alice_Meadow-Park_front.png`
        `002_1989-08_Alice_Meadow-Park_back.png`
        `003.png` (when no metadata and no side label are supplied)
    """
    norm = normalize_back_meta(meta)
    prefix = f"{position:0{max(1, pad)}d}"
    ext_clean = ext if ext.startswith(".") else f".{ext}"
    side_clean = slugify_segment(side.lower(), max_len=12) if side else ""
    suffix = f"_{side_clean}{ext_clean}" if side_clean else ext_clean
    if len(prefix) + len(suffix) > max_len:
        raise ValueError(f"max_len={max_len} too small for required filename {prefix}{suffix!r}")

    parts: list[str] = []
    date_slug = format_date_slug(norm.date)
    if date_slug:
        parts.append(date_slug)
    if norm.people:
        people_slug = "-".join(s for p in norm.people[:3] if (s := slugify_segment(p, max_len=20)))
        if people_slug:
            parts.append(people_slug)
    if norm.location:
        loc_slug = slugify_segment(norm.location, max_len=32)
        if loc_slug:
            parts.append(loc_slug)
    if norm.notes and not (norm.people or norm.location):
        notes_slug = slugify_segment(norm.notes, max_len=32)
        if notes_slug:
            parts.append(notes_slug)

    if not parts:
        return f"{prefix}{suffix}"

    budget = max_len - len(prefix) - len(suffix) - 1
    if budget <= 0:
        return f"{prefix}{suffix}"
    middle = "_".join(parts)
    if len(middle) > budget:
        middle = middle[:budget].rstrip("_-")
    return f"{prefix}_{middle}{suffix}" if middle else f"{prefix}{suffix}"


def _summary_line(meta: PhotoBackMeta) -> str:
    pieces: list[str] = []
    if meta.people:
        pieces.append(", ".join(meta.people))
    if meta.location:
        pieces.append(meta.location)
    if meta.date.raw:
        pieces.append(meta.date.raw)
    elif slug := format_date_slug(meta.date):
        pieces.append(slug)
    if meta.notes:
        pieces.append(meta.notes)
    if pieces:
        return " — ".join(pieces)
    return meta.transcription.replace("\n", " / ")


def _keywords(meta: PhotoBackMeta) -> list[str]:
    kws: list[str] = list(meta.people)
    if meta.location:
        kws.append(meta.location)
    if meta.date.year is not None:
        kws.append(str(meta.date.year))
    if meta.date.season:
        kws.append(meta.date.season)
    if meta.date.quarter is not None:
        kws.append(f"Q{meta.date.quarter}")
    seen: set[str] = set()
    out: list[str] = []
    for kw in kws:
        if kw.lower() not in seen:
            seen.add(kw.lower())
            out.append(kw)
    return out


def build_png_text(meta: PhotoBackMeta | Mapping[str, Any] | None, *, side: str | None = None) -> dict[str, str]:
    """Build standard PNG text chunk key-value pairs (`Description`, `Creation Time`, `Keywords`, `Comment`, `strata:photo_back`)."""
    norm = normalize_back_meta(meta)
    chunks: dict[str, str] = {}
    if not norm.has_content() and not side:
        return chunks

    summary = _summary_line(norm)
    if summary:
        chunks["Description"] = summary
    if iso := norm.date.iso_partial():
        chunks["Creation Time"] = iso
    if kws := _keywords(norm):
        chunks["Keywords"] = ", ".join(kws)
    if norm.transcription:
        chunks["Comment"] = norm.transcription

    payload: dict[str, Any] = norm.to_dict()
    if side:
        payload["side"] = side
    chunks["strata:photo_back"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return chunks


def write_photo_with_metadata(
    src_path: str,
    dst_path: str,
    meta: PhotoBackMeta | Mapping[str, Any] | None,
    *,
    side: str | None = None,
) -> None:
    """Copy a PNG from `src_path` to `dst_path` while embedding lossless PNG text chunks and standard EXIF metadata."""
    from PIL import Image, PngImagePlugin

    norm = normalize_back_meta(meta)
    text_chunks = build_png_text(norm, side=side)
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in text_chunks.items():
        try:
            v.encode("latin-1")
            pnginfo.add_text(k, v)
        except UnicodeEncodeError:
            pnginfo.add_itxt(k, v)

    payload_ascii: str | None = None
    if norm.has_content() or side:
        payload_dict: dict[str, Any] = norm.to_dict()
        if side:
            payload_dict["side"] = side
        payload_ascii = json.dumps(payload_dict, ensure_ascii=True, separators=(",", ":"))

    out_dir = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".photo-meta-", suffix=".png", dir=out_dir)
    os.close(fd)
    try:
        with Image.open(src_path) as im:
            im.load()
            exif = Image.Exif()
            src_exif = im.getexif()
            if 0x0112 in src_exif:
                exif[0x0112] = src_exif[0x0112]  # preserve Orientation
            if desc := text_chunks.get("Description"):
                exif[0x010E] = desc  # ImageDescription (IFD0)
            dt = norm.date.exif_datetime()
            if dt:
                exif[0x0132] = dt  # DateTime (IFD0)
            if dt or payload_ascii:
                exif_ifd = exif.get_ifd(0x8769)  # ExifIFD
                if dt:
                    exif_ifd[0x9003] = dt  # DateTimeOriginal
                if payload_ascii:
                    exif_ifd[0x9286] = b"ASCII\x00\x00\x00" + payload_ascii.encode("ascii")  # UserComment
            save_kwargs: dict[str, Any] = {"pnginfo": pnginfo}
            if len(exif) > 0:
                save_kwargs["exif"] = exif.tobytes()
            im.save(tmp_path, format="PNG", **save_kwargs)
        os.replace(tmp_path, dst_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def read_photo_metadata(path: str) -> dict[str, Any]:
    """Read back embedded `strata:photo_back` JSON and standard PNG text chunks from a PNG file."""
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        info = dict(im.info)
    out: dict[str, Any] = {}
    for k in ("Description", "Creation Time", "Keywords", "Comment"):
        if k in info and isinstance(info[k], str):
            out[k] = info[k]
    raw_json = info.get("strata:photo_back")
    if isinstance(raw_json, str):
        with contextlib.suppress(ValueError):
            out["photo_back"] = json.loads(raw_json)
    return out
