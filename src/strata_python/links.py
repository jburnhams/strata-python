"""Links to files under an app's folder that a page can fetch without the server asking its database anything.

A picture on a page (a face crop, a thumbnail, a keyframe) was served by a route that first looked up its row to check
the file belonged to what the page asked for. A page of hundreds of pictures then held hundreds of database
connections, and the reels People tab ran the shared Postgres server out of them (2026-11-28). Here the check happens
once, when the server writes the URL into an answer it already read the database for: the URL carries an HMAC of the
file's path under the app's own secret key, so the route that serves it only checks the signature and reads the file.
The key never leaves the server, so a URL cannot be guessed or walked from one to the next (128 bits), and a path
cannot be made up to reach another file:

    LINKS = Links(SETTINGS.home())                       # signs paths under the folder; key in <folder>/links.key
    LINKS.url("face-crops/3/812.webp")                   # "/api/files/<signature>/face-crops/3/812.webp"
    web.add_files(app, LINKS, fill=fetch_crop)           # serves them (before add_web); fill makes a missing one

A link is for good: it names a path, not a moment, so it suits files whose content a path names for good (a face id's
crop, a recipe's output under its cache key); a file that changes under one name needs a new name. A new key
(deleting `links.key`) makes every link already given out answer 404. Standard library only."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import posixpath
import secrets
import threading

KEY_FILE = "links.key"
PREFIX = "/api/files"


class Links:
    """Signs and checks relative paths under `root`, with the key kept in `root/links.key` (made on first use, mode
    0600). `prefix` is the route `web.add_files` serves them at."""

    def __init__(self, root: str | os.PathLike[str], *, prefix: str = PREFIX, key_file: str | None = None) -> None:
        self.root = os.fspath(root)
        self.prefix = prefix.rstrip("/")
        self.key_file = key_file or os.path.join(self.root, KEY_FILE)
        self._key: bytes | None = None
        self._lock = threading.Lock()

    def key(self) -> bytes:
        """The secret key, read once, or made: by an exclusive create, so two processes starting at once agree."""
        if self._key is None:
            with self._lock:
                if self._key is None:
                    self._key = _load_or_make(self.key_file)
        return self._key

    def sign(self, path: str) -> str:
        """The signature of a relative path (ValueError for one that is absolute or climbs out)."""
        p = clean(path)
        if os.path.join(self.root, *p.split("/")) == os.path.abspath(self.key_file) or p == KEY_FILE:
            raise ValueError("the key file is never linked")
        mac = hmac.new(self.key(), p.encode(), hashlib.sha256).digest()[:16]
        return base64.urlsafe_b64encode(mac).rstrip(b"=").decode()

    def url(self, path: str) -> str:
        """The URL a page fetches the file at (the app's base path still goes in front, as for any API path)."""
        return f"{self.prefix}/{self.sign(path)}/{clean(path)}"

    def check(self, signature: str, path: str) -> str | None:
        """The file's full path when `signature` is the path's, else None (a bad path is None too, never an error,
        so an answer says nothing about why)."""
        try:
            good = self.sign(path)
        except ValueError:
            return None
        if not hmac.compare_digest(good, signature):
            return None
        return os.path.join(self.root, *clean(path).split("/"))


def clean(path: str) -> str:
    """A relative path in `/` form with nothing that leaves its folder (ValueError otherwise)."""
    p = path.replace("\\", "/")
    norm = posixpath.normpath(p)
    if not p or p.startswith("/") or norm.startswith("../") or norm in (".", "..") or ":" in p.split("/")[0]:
        raise ValueError(f"{path!r} is not a path inside the folder")
    return norm


def _load_or_make(file: str) -> bytes:
    try:
        with open(file, "rb") as f:
            key = f.read()
        if len(key) >= 32:
            return key
        raise ValueError(
            f"{file} holds no key: delete it to make a new one (links already given out then stop working)"
        )
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    key = secrets.token_bytes(32)
    tmp = f"{file}.{secrets.token_hex(4)}.part"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    try:
        os.link(tmp, file)  # fails if another process made it first: then theirs is the key
    except FileExistsError:
        pass
    except OSError:  # a file system without hard links: replace only if still missing (a narrow race, same outcome)
        if not os.path.exists(file):
            os.replace(tmp, file)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    with open(file, "rb") as f:
        return f.read()
