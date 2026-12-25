"""browse over real files, through a real app."""

import io
import os
import subprocess
import sys
import tarfile
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from strata_python import browse, web

UP = {"X-Upload": "1"}


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "shared"
    (r / "photos").mkdir(parents=True)
    Image.new("RGB", (64, 48), "red").save(r / "photos" / "red.png")
    (r / "notes.txt").write_text("hello world")
    (r / "page.html").write_text("<script>alert(1)</script>")
    (r / "drawing.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (r / ".secret").write_text("no")
    (tmp_path / "outside.txt").write_text("no")
    (r / "way-out").symlink_to(tmp_path / "outside.txt")
    (r / "inside-link").symlink_to(r / "notes.txt")
    return r


@pytest.fixture
def client(root, tmp_path):
    app = FastAPI()
    web.add_error_handlers(app)
    streams = browse.add_browser(app, "/api/files", lambda: str(root), cache_dir=tmp_path / "cache")
    with TestClient(app) as c:
        yield c
    streams.close()


def names(client, path=""):
    return [e["name"] for e in client.get("/api/files", params={"path": path}).json()["entries"]]


def test_listing_has_folders_first_and_no_hidden_or_escaping_names(client):
    assert names(client) == ["photos", "drawing.svg", "inside-link", "notes.txt", "page.html"]
    assert names(client, "photos") == ["red.png"]
    assert client.get("/api/files", params={"path": "nope"}).status_code == 404


@pytest.mark.parametrize("path", ["..%2Foutside.txt", "way-out", ".secret", "photos%2F..%2F..%2Foutside.txt"])
def test_nothing_outside_the_folder_or_hidden_is_served(client, path):
    assert client.get(f"/api/files/raw/{path}").status_code in (400, 404)


def test_files_download_with_ranges_and_pages_are_never_run(client):
    got = client.get("/api/files/raw/notes.txt", headers={"Range": "bytes=0-4"})
    assert (got.status_code, got.text) == (206, "hello")
    page = client.get("/api/files/raw/page.html")
    assert page.headers["content-type"].startswith("text/plain")
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in client.get("/api/files/raw/drawing.svg").headers["content-security-policy"]
    saved = client.get("/api/files/raw/photos/red.png", params={"download": True})
    assert "attachment" in saved.headers["content-disposition"]


def test_an_upload_never_replaces_what_is_there(client, root):
    for n, expected in [(1, "notes (2).txt"), (2, "notes (3).txt")]:
        got = client.put("/api/files/raw/notes.txt", content=f"new {n}", headers=UP)
        assert got.json() == {"name": expected, "path": expected}
    assert (root / "notes.txt").read_text() == "hello world"
    assert (root / "notes (2).txt").read_text() == "new 1"
    got = client.put("/api/files/raw/photos/new.bin", content=b"x", headers=UP)
    assert got.status_code == 201
    assert sorted(os.listdir(root / "photos")) == ["new.bin", "red.png"]  # no temporary file left


def test_what_an_upload_refuses(client, root):
    assert client.put("/api/files/raw/a.txt", content="x").status_code == 403
    for bad in [".hidden", "..%2Fescape"]:
        assert client.put(f"/api/files/raw/{bad}", content="x", headers=UP).status_code in (400, 404)
    assert client.put("/api/files/raw/nowhere/a.txt", content="x", headers=UP).status_code == 404
    huge = {**UP, "content-length": str(10**18)}
    assert client.put("/api/files/raw/a.txt", content=b"", headers=huge).status_code == 507
    assert not (root / "a.txt").exists()


def test_there_is_no_way_to_remove_or_rename(client):
    assert client.delete("/api/files/raw/notes.txt").status_code == 405
    assert client.patch("/api/files/raw/notes.txt").status_code == 405


def test_new_folders(client):
    assert client.post("/api/files/folder", params={"path": "photos/2026"}, headers=UP).status_code == 201
    assert client.post("/api/files/folder", params={"path": "photos/2026"}, headers=UP).status_code == 409
    assert client.post("/api/files/folder", params={"path": "x"}).status_code == 403


def test_without_a_folder_there_is_nothing(tmp_path):
    app = FastAPI()
    browse.add_browser(app, "/api/files", lambda: "", cache_dir=tmp_path)
    assert TestClient(app).get("/api/files").status_code == 404


def test_pictures(client, root):
    thumb = client.get("/api/files/thumb/photos/red.png", params={"px": 32})
    assert Image.open(io.BytesIO(thumb.content)).size == (32, 24)
    assert client.get("/api/files/image/photos/red.png").headers["content-type"] == "image/jpeg"
    assert client.get("/api/files/thumb/notes.txt").status_code == 404
    (root / "bad.jpg").write_bytes(b"not a picture")
    assert client.get("/api/files/thumb/bad.jpg").status_code == 404
    assert client.get("/api/files/image/bad.jpg").status_code == 415


def test_archives_list_their_contents(client, root):
    with zipfile.ZipFile(root / "a.zip", "w") as z:
        z.writestr("one.txt", "1")
    with tarfile.open(root / "b.tar.gz", "w:gz") as t:
        t.add(root / "notes.txt", "two.txt")
    assert client.get("/api/files/contents", params={"path": "a.zip"}).json()["members"] == [
        {"name": "one.txt", "size": 1}
    ]
    assert client.get("/api/files/contents", params={"path": "b.tar.gz"}).json()["total"] == 1
    (root / "c.zip").write_text("no")
    assert client.get("/api/files/contents", params={"path": "c.zip"}).status_code == 415


def test_subtitles_become_webvtt(client, root):
    (root / "film.en.srt").write_bytes("1\r\n00:00:01,000 --> 00:00:02,500\r\ncaf\xe9, yes\r\n".encode("cp1252"))
    text = client.get("/api/files/subtitles/film.en.srt").text
    assert text.startswith("WEBVTT\n\n")
    assert "00:00:01.000 --> 00:00:02.500\ncaf\xe9, yes" in text
    assert browse.subtitles_beside(str(root), "film.mp4")[0].label == "en"
    assert browse.to_vtt(b"WEBVTT\n") == "WEBVTT\n"
    assert client.get("/api/files/subtitles/notes.txt").status_code == 404


def test_names_are_numbered_before_the_extension():
    assert [browse.numbered(n, 2) for n in ("a.tar.gz", "README", "a.txt")] == [
        "a.tar (2).gz",
        "README (2)",
        "a (2).txt",
    ]


def test_an_office_document_without_libreoffice_says_so(tmp_path):
    (tmp_path / "a.docx").write_bytes(b"x")
    with pytest.raises(Exception, match="not installed"):
        browse.office_pdf(str(tmp_path / "a.docx"), str(tmp_path / "c"), program="no-such-program")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for soffice is a shell script")
def test_an_office_document_is_converted_once(client, root, tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "soffice"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/sh\nwhile [ "$1" != --outdir ]; do shift; done\nprintf %%PDF > "$2/a.pdf"\necho run >> "$0.log"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    (root / "a.docx").write_bytes(b"x")
    assert client.get("/api/files/pdf/a.docx").content == b"%PDF"
    assert client.get("/api/files/pdf/a.docx").content == b"%PDF"
    assert (fake.parent / "soffice.log").read_text().split() == ["run"]
    assert client.get("/api/files/pdf/notes.txt").status_code == 404


def test_a_video_is_described_and_streamed(client, root):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=5",
         "-c:v", "libx264", str(root / "my film.mp4")],
        check=True,
    )  # fmt: skip
    info = client.get("/api/files/info", params={"path": "my film.mp4"}).json()
    assert info["mime"] == "video/mp4"
    stream = info["stream"]
    assert stream["direct"] is True
    assert stream["qualities"] == ["240p"]
    url = "/api/files/" + stream["url"]
    master = client.get(url)
    assert "240p/index.m3u8" in master.text
    base = url.rsplit("/", 1)[0]
    assert "seg_00001.ts" in client.get(f"{base}/240p/index.m3u8").text
    assert client.get(f"{base}/240p/seg_00000.ts").headers["content-type"] == "video/mp2t"
    assert client.get(f"{base}/240p/seg_00009.ts").status_code == 404
    assert client.get(f"{base}/999p/index.m3u8").status_code == 404
    assert client.get("/api/files/thumb/my film.mp4").content.startswith(b"\xff\xd8")
    (root / "broken.mp4").write_text("nope")
    assert client.get("/api/files/info", params={"path": "broken.mp4"}).json()["problem"]
    assert client.get(f"/api/files/hls/{browse.token_of('broken.mp4')}/master.m3u8").status_code == 415
    assert client.get("/api/files/info", params={"path": "notes.txt"}).json()["stream"] is None


def test_a_video_under_a_second_still_has_a_thumbnail(client, root):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=0.4",
         "-c:v", "libx264", str(root / "blink.mp4")],
        check=True,
    )  # fmt: skip
    assert client.get("/api/files/thumb/blink.mp4").content.startswith(b"\xff\xd8")


def test_a_failed_copy_leaves_nothing_behind(tmp_path, monkeypatch):
    temp = tmp_path / ".upload"
    temp.write_bytes(b"data")

    def fail(*_):
        raise OSError("full")

    monkeypatch.setattr(browse.os, "link", fail)
    monkeypatch.setattr(browse.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="full"):
        browse.keep_both(str(temp), str(tmp_path), "a.txt")
    assert not (tmp_path / "a.txt").exists()
