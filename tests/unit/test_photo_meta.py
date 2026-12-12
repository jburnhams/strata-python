"""Unit tests for `strata_python.photo_meta`."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from strata_python.photo_meta import (
    PhotoBackMeta,
    PhotoDate,
    format_date_slug,
    format_photo_filename,
    normalize_back_meta,
    read_photo_metadata,
    write_photo_with_metadata,
)


def test_normalize_derives_quarter_and_season_only_from_month() -> None:
    meta = normalize_back_meta(
        {
            "transcription": "  Alice  \n\n  August 1989 \n at Meadow Park ",
            "date": {"year": 1989, "quarter": None, "season": None, "month": 8, "day": None, "raw": "August 1989"},
            "location": "  Meadow Park ",
            "people": ["Alice", "alice", " ", "Bob"],
            "notes": "  ",
        }
    )
    assert meta.transcription == "Alice\nAugust 1989\nat Meadow Park"
    assert meta.date == PhotoDate(year=1989, quarter=3, season="summer", month=8, day=None, raw="August 1989")
    assert meta.date.iso_partial() == "1989-08"
    assert meta.date.exif_datetime() is None
    assert meta.location == "Meadow Park"
    assert meta.people == ("Alice", "Bob")
    assert meta.notes is None


def test_normalize_never_guesses_missing_fields_and_rejects_invalid_day() -> None:
    meta = normalize_back_meta(
        {
            "transcription": "1988",
            "date": {"year": 1988, "quarter": None, "season": None, "month": None, "day": None, "raw": "1988"},
            "location": None,
            "people": [],
            "notes": None,
        }
    )
    assert meta.date == PhotoDate(year=1988, quarter=None, season=None, month=None, day=None, raw="1988")
    assert meta.date.iso_partial() == "1988"

    bad_day = normalize_back_meta({"date": {"year": 1989, "month": 2, "day": 30}})
    assert bad_day.date.day is None
    assert bad_day.date.quarter == 1
    assert bad_day.date.season == "winter"

    exact = normalize_back_meta({"date": {"year": 1989, "month": 12, "day": 25}})
    assert exact.date.exif_datetime() == "1989:12:25 00:00:00"
    assert exact.date.quarter == 4
    assert exact.date.season == "winter"

    fall = normalize_back_meta({"date": {"year": 1991, "season": "Fall"}})
    assert fall.date.season == "autumn"
    assert fall.date.quarter is None
    assert fall.date.month is None


def test_format_date_slug_variants() -> None:
    assert format_date_slug(PhotoDate(year=1989, month=8, day=14)) == "1989-08-14"
    assert format_date_slug(PhotoDate(year=1989, month=8)) == "1989-08"
    assert format_date_slug(PhotoDate(year=1989, season="summer")) == "1989-summer"
    assert format_date_slug(PhotoDate(year=1989, quarter=3)) == "1989-Q3"
    assert format_date_slug(PhotoDate(year=1989)) == "1989"
    assert format_date_slug(PhotoDate(month=12, day=25)) == "Dec-25"
    assert format_date_slug(PhotoDate(month=12)) == "Dec"
    assert format_date_slug(PhotoDate(season="winter")) == "winter"
    assert format_date_slug(PhotoDate(quarter=2)) == "Q2"
    assert format_date_slug(PhotoDate()) == ""


def test_format_photo_filename_keeps_fronts_and_backs_adjacent() -> None:
    meta = normalize_back_meta(
        {
            "date": {"year": 1989, "month": 8},
            "people": ["Alice", "Bob"],
            "location": "Meadow Park / East",
        }
    )
    front = format_photo_filename(1, meta, side="front")
    back = format_photo_filename(2, meta, side="back")
    assert front == "001_1989-08_Alice-Bob_Meadow-Park-East_front.png"
    assert back == "002_1989-08_Alice-Bob_Meadow-Park-East_back.png"
    assert sorted([back, front]) == [front, back]

    # Empty metadata falls back cleanly
    assert format_photo_filename(3, PhotoBackMeta()) == "003.png"
    assert format_photo_filename(4, None, side="back") == "004_back.png"

    # Length cap preserves prefix and side suffix
    long_meta = normalize_back_meta({"location": "A" * 100, "people": ["PersonOne", "PersonTwo", "PersonThree"]})
    capped = format_photo_filename(12, long_meta, side="front", max_len=60)
    assert len(capped) <= 60
    assert capped.startswith("012_")
    assert capped.endswith("_front.png")


def test_write_and_read_png_metadata_round_trip(tmp_path: Path) -> None:
    src = tmp_path / "raw.png"
    dst = tmp_path / "tagged.png"
    Image.new("RGB", (16, 12), (40, 80, 120)).save(src)

    meta = normalize_back_meta(
        {
            "transcription": "Alice & Bob\nAugust 1989\nMeadow Park",
            "date": {"year": 1989, "month": 8, "raw": "August 1989"},
            "location": "Meadow Park",
            "people": ["Alice", "Bob"],
            "notes": "Summer picnic",
        }
    )
    write_photo_with_metadata(str(src), str(dst), meta, side="front")

    got = read_photo_metadata(str(dst))
    assert got["Creation Time"] == "1989-08"
    assert "Alice, Bob" in got["Description"]
    assert "Meadow Park" in got["Keywords"]
    assert got["Comment"] == "Alice & Bob\nAugust 1989\nMeadow Park"
    assert got["photo_back"]["side"] == "front"
    assert got["photo_back"]["date"]["quarter"] == 3
    assert got["photo_back"]["date"]["season"] == "summer"
    assert got["photo_back"]["date"]["day"] is None

    # Verify EXIF chunk was written (ExifIFD UserComment, no fabricated DateTimeOriginal, Orientation preserved)
    with Image.open(dst) as im:
        exif = im.getexif()
        assert "Alice" in str(exif.get(0x010E, ""))
        exif_ifd = exif.get_ifd(0x8769)
        assert 0x9003 not in exif_ifd
        assert 0x9286 in exif_ifd
        assert bytes(exif_ifd[0x9286]).startswith(b"ASCII\x00\x00\x00")

    # Superscript digits must not raise ValueError
    assert normalize_back_meta({"date": {"day": "²"}}).date.day is None
    # Batch padding keeps >=1000 positions sorted
    assert format_photo_filename(999, None, pad=4) < format_photo_filename(1000, None, pad=4)
