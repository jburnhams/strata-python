"""Signed links to files on disk: the path's HMAC under the app's key, checked without a database."""

from __future__ import annotations

import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi import FastAPI

from strata_python import web
from strata_python.links import KEY_FILE, Links, clean


def test_a_link_is_the_paths_signature_and_only_that_path_passes(tmp_path: Path):
    links = Links(tmp_path)
    url = links.url("face-crops/3/812.webp")
    prefix, sig, rest = url[: len("/api/files")], url.split("/")[3], "/".join(url.split("/")[4:])
    assert (prefix, rest, len(sig)) == ("/api/files", "face-crops/3/812.webp", 22)
    assert links.check(sig, "face-crops/3/812.webp") == os.path.join(str(tmp_path), "face-crops", "3", "812.webp")
    assert links.check(sig, "face-crops/3/813.webp") is None  # the next id is not reachable with this one's link
    assert links.check(sig[:-1] + ("A" if sig[-1] != "A" else "B"), "face-crops/3/812.webp") is None
    assert links.check(sig, "../outside") is None
    assert links.sign("a/./b") == links.sign("a/b")  # one path, one signature


@pytest.mark.parametrize("bad", ["", "/etc/passwd", "../x", "a/../../x", "..", ".", "C:/x", "c:\\x"])
def test_paths_that_leave_the_folder_are_refused(bad: str, tmp_path: Path):
    with pytest.raises(ValueError, match="not a path inside"):
        clean(bad)
    assert Links(tmp_path).check("x", bad) is None


def test_the_key_is_made_once_private_and_never_linked(tmp_path: Path):
    a = Links(tmp_path / "home")
    sig = a.sign("x.jpg")
    key = tmp_path / "home" / KEY_FILE
    assert key.stat().st_size == 32
    if os.name != "nt":
        assert key.stat().st_mode & 0o777 == 0o600
    assert Links(tmp_path / "home").sign("x.jpg") == sig  # another process reads the same key
    assert Links(tmp_path / "other").sign("x.jpg") != sig  # another app's key signs differently
    with pytest.raises(ValueError, match="never linked"):
        a.sign(KEY_FILE)
    assert a.check(sig, KEY_FILE) is None
    key.write_bytes(b"short")
    with pytest.raises(ValueError, match="holds no key"):
        Links(tmp_path / "home").key()


def test_processes_starting_together_agree_on_one_key(tmp_path: Path):
    keys: list[bytes] = []
    threads = [threading.Thread(target=lambda: keys.append(Links(tmp_path).key())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(keys)) == 1
    assert [p.name for p in tmp_path.iterdir()] == [KEY_FILE]  # no temp file left behind


def _get(url: str) -> tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read(), r.headers.get("Cache-Control", "")
    except urllib.error.HTTPError as e:
        return e.code, b"", ""


def test_add_files_serves_from_disk_and_fills_a_missing_file_once(tmp_path: Path, live_app):
    links = Links(tmp_path)
    (tmp_path / "thumbs").mkdir()
    (tmp_path / "thumbs" / "1.jpg").write_bytes(b"\xff\xd8jpeg")
    asked: list[str] = []

    def fill(path: str) -> bytes | None:
        asked.append(path)
        return b"RIFF....WEBPcrop" if path.startswith("crops/") else b"\x89PNG\r\n" if path == "bare/1" else None

    app = FastAPI()
    web.add_files(app, links, fill=fill)
    with live_app(app) as base:
        status, body, cache = _get(base + links.url("thumbs/1.jpg"))
        assert (status, body) == (200, b"\xff\xd8jpeg")
        assert "immutable" in cache
        for _ in range(2):
            assert _get(base + links.url("crops/7.webp"))[:2] == (200, b"RIFF....WEBPcrop")
        assert asked == ["crops/7.webp"]  # the second came from the disk
        assert (tmp_path / "crops" / "7.webp").read_bytes() == b"RIFF....WEBPcrop"
        assert _get(base + links.url("other/9.webp"))[0] == 404  # fill said no
        with urllib.request.urlopen(base + links.url("bare/1")) as r:  # no extension: the type from its first bytes
            assert r.headers["Content-Type"] == "image/png"
        with urllib.request.urlopen(base + links.url("crops/7.webp")) as r:
            assert r.headers["Content-Type"] == "image/webp"
        (tmp_path / "bare" / "2").write_bytes(b"plain")
        with urllib.request.urlopen(base + links.url("bare/2")) as r:
            assert r.headers["Content-Type"] == "application/octet-stream"
        sig = links.sign("thumbs/1.jpg")
        assert _get(f"{base}/api/files/{sig}/thumbs/2.jpg")[0] == 404  # one link does not open its neighbour


def test_add_files_without_fill_is_404_for_a_missing_file(tmp_path: Path, live_app):
    links = Links(tmp_path, prefix="/api/pictures/")
    app = FastAPI()
    web.add_files(app, links)
    with live_app(app) as base:
        assert links.url("a.png").startswith("/api/pictures/")
        assert _get(base + links.url("a.png"))[0] == 404
