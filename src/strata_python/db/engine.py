"""Engines and sessions.

A Postgres engine is bounded, because every app shares one server (max_connections 100 on the owner's machine) and an
unbounded or slow pool let one app's burst starve the rest: the reels People tab loaded hundreds of face crops at once
and ran the server's 50 connections out (2026-11-28). So each engine (`POOL`, overridable per process by `STRATA_DB_*`
variables or per call by `connect(**kw)`):

- keeps `pool_size` 2 connections open while idle and opens up to `max` 30 in all; the ones past 2 close on return;
- waits at most `wait_s` 10 s for a free one, then raises `sqlalchemy.exc.TimeoutError` (a server answers 503 for it,
  see `db.web.add_database`), so a burst queues briefly instead of failing or growing without end;
- has the server cancel a statement after `statement_s` 120 s (`statement_timeout`), so a hung query is killed and its
  connection goes back to the pool; migrations lift it for their own transaction (`migrations._prepare`);
- has the server end a session that holds a transaction open and does nothing for `idle_in_transaction_s` 120 s
  (`idle_in_transaction_session_timeout`), so a request or a job that forgot to finish one gives its connection back;
- checks a connection before handing it out (`pool_pre_ping`), so a server restart costs one reconnect, not an error.

So code must not hold a transaction across slow work: a job that reads a row and then runs ffmpeg or calls a service
commits (or closes its session) first, and opens a new one to write what it found. A Session's transaction starts at its
first query and lasts until `commit()`/`rollback()`/`close()`; `commit()` gives the connection back to the pool and
the Session takes another at its next query (with `expire_on_commit=False` the rows it read stay readable)."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session

from .config import normalise_url, url_for
from .guard import check_url

APP_NAME = re.compile(r"[a-z][a-z0-9_-]*")


POOL: dict[str, float] = {"pool_size": 2, "max": 30, "wait_s": 10, "statement_s": 120, "idle_in_transaction_s": 120}
"""The defaults for a Postgres engine (see the module docstring); 0 turns a timeout off."""

_ENV = {
    "pool_size": "STRATA_DB_POOL_SIZE",
    "max": "STRATA_DB_POOL_MAX",
    "wait_s": "STRATA_DB_POOL_WAIT_S",
    "statement_s": "STRATA_DB_STATEMENT_TIMEOUT_S",
    "idle_in_transaction_s": "STRATA_DB_IDLE_IN_TRANSACTION_S",
}


def pool_settings(**given: float | None) -> dict[str, float]:
    """`POOL`, then the process's `STRATA_DB_*` variables, then what the caller gave (None keeps the one before)."""
    out = dict(POOL)
    for k, var in _ENV.items():
        if raw := os.environ.get(var):
            try:
                out[k] = float(raw)
            except ValueError:
                raise ValueError(f"{var}={raw!r} is not a number") from None
    out.update({k: float(v) for k, v in given.items() if v is not None})
    if out["max"] < 1 or out["pool_size"] < 0 or out["pool_size"] > out["max"]:
        raise ValueError(
            f"a pool needs 0 <= pool_size <= max and max >= 1, not {out['pool_size']:g} and {out['max']:g}"
        )
    return out


def connect(
    app_or_url: str,
    *,
    statement_s: float | None = None,
    idle_in_transaction_s: float | None = None,
    **kw: Any,
) -> Engine:
    """Engine for an app name ("notes": see config.url_for) or a URL / SQLite path.
    SQLite gets foreign keys on, WAL and a busy timeout, so it behaves like the server in tests.
    Postgres gets a bounded pool and server-side timeouts (the module docstring); `statement_s` and
    `idle_in_transaction_s` override them for this engine, and any `create_engine` argument in `kw` wins.
    A real Postgres database needs `STRATA_DB_LIVE=1` and is never allowed during tests (strata_python.db.guard)."""
    url = url_for(app_or_url) if APP_NAME.fullmatch(app_or_url) else normalise_url(app_or_url)
    check_url(url, f"connect({app_or_url!r})" if "://" not in app_or_url else "connect(url)")
    return make_engine(url, statement_s=statement_s, idle_in_transaction_s=idle_in_transaction_s, **kw)


def make_engine(
    url: str, *, statement_s: float | None = None, idle_in_transaction_s: float | None = None, **kw: Any
) -> Engine:
    """`connect` without the live-database check, for a process given a URL that was checked where it was chosen
    (a job process: `tasks.child`)."""
    postgres = make_url(url).get_backend_name() == "postgresql"
    p = pool_settings(statement_s=statement_s, idle_in_transaction_s=idle_in_transaction_s)
    engine = create_engine(url, **(_bounded(kw, p) if postgres else kw))
    if postgres:
        postgres_timeouts(engine, p["statement_s"], p["idle_in_transaction_s"])
    if engine.dialect.name == "sqlite":
        sqlite_pragmas(engine)
        file = engine.url.database
        if file and file != ":memory:" and not file.startswith("file:"):
            os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)  # a fallback in a folder not made yet
    return engine


def _bounded(kw: dict[str, Any], p: dict[str, float]) -> dict[str, Any]:
    """The pool arguments, unless the caller chose its own pool class."""
    if "poolclass" not in kw:
        size = int(p["pool_size"])
        kw = {"pool_size": size, "max_overflow": int(p["max"]) - size, "pool_timeout": p["wait_s"], **kw}
    kw.setdefault("pool_pre_ping", True)
    return kw


def postgres_timeouts(engine: Engine, statement_s: float, idle_in_transaction_s: float = 0) -> None:
    """Set the server-side timeouts on every new connection of `engine` (0 leaves one at the server's default, off).
    By a SET on connect rather than libpq `options` in the URL, so `engine.url` stays the URL the app chose (a job
    process is given it, and connects with its own settings)."""
    sets = [
        f"SET {name} = {round(s * 1000)}"
        for name, s in (
            ("statement_timeout", statement_s),
            ("idle_in_transaction_session_timeout", idle_in_transaction_s),
        )
        if s > 0
    ]
    if not sets:
        return

    def on_connect(dbapi_conn: Any, _record: Any) -> None:
        # autocommit for the SETs, so they are session settings and leave no transaction open (SQLAlchemy's recipe)
        was = dbapi_conn.autocommit
        dbapi_conn.autocommit = True
        c = dbapi_conn.cursor()
        for sql in sets:
            c.execute(sql)
        c.close()
        dbapi_conn.autocommit = was

    event.listen(engine, "connect", on_connect)


def sqlite_pragmas(engine: Engine, wal: bool = True) -> None:
    """Foreign keys on, a 30 s busy timeout and (for a file) WAL on every new SQLite connection of `engine`."""

    def on_connect(dbapi_conn: Any, _record: Any) -> None:
        if not isinstance(dbapi_conn, sqlite3.Connection):
            return
        c = dbapi_conn.cursor()
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("PRAGMA busy_timeout = 30000")
        if wal and engine.url.database not in (None, "", ":memory:"):
            c.execute("PRAGMA journal_mode = WAL")
        c.close()

    event.listen(engine, "connect", on_connect)


@contextmanager
def session(engine: Engine, **kw: Any) -> Generator[Session]:
    """A Session that is closed afterwards (commit yourself: s.commit())."""
    with Session(engine, **kw) as s:
        yield s
