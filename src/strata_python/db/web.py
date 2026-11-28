"""A FastAPI server's records: one engine per app, opened and migrated on the first request that needs it, a session
per request, and the engine disposed when the server stops.

    from strata_python.db.web import DbSession, add_database

    app = web.base_app("notes", __version__, SETTINGS)
    add_database(app, Project.load(__file__), default=lambda: local_url(SETTINGS))

    @app.get("/api/notes")
    def notes(db: DbSession) -> list[NoteOut]:
        return [NoteOut.of(n) for n in db.scalars(select(Note))]

Every app with records behind its server wrote this glue (flashtap's `learners/db.py` and `_records`, issue #39). The
engine is lazy so a server nobody records on never creates a database and its other routes never wait for a
migration; `default` (a URL, a path, or a function giving one, read when the engine opens) keeps a checkout or a
deployment with no database configured working on a local SQLite file. Needs the `[db]` extra.

The engine is bounded like every Postgres engine (`engine.POOL`: 2 idle, 30 at most, a 10 s wait, a 2 min statement
timeout) and, being a request engine, also ends a session left idle in a transaction for `REQUEST_IDLE_IN_TRANSACTION_S`.
A request that waited the 10 s for a connection is answered 503 with `Retry-After`, in the `ErrorBody` shape, instead
of a 500: the server is busy, not broken."""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.orm import Session

from strata_python.contracts import ErrorBody

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from .project import Project

STATE = "strata_db"  # the attribute on app.state
REQUEST_IDLE_IN_TRANSACTION_S = 120.0
"""A request's session idle in a transaction this long is ended by the server (unless `STRATA_DB_IDLE_IN_TRANSACTION_S`
says otherwise): a route that forgot to close it, or held it across a slow call, gives the connection back."""


class Database:
    """The app's engine, opened once on first use (thread-safe: sync routes run in a pool) and disposed by `close`."""

    def __init__(self, project: Project, url: str | None = None, default: str | Callable[[], str] | None = None):
        self.project, self.url, self.default = project, url, default
        self._engine: Engine | None = None
        self._lock = threading.Lock()

    @property
    def opened(self) -> bool:
        return self._engine is not None

    def engine(self) -> Engine:
        """The migrated engine, opened on the first call. A failure (a bad URL, a migration that fails) is raised to
        that request and tried again on the next one, so a fixed configuration needs no restart."""
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    d = self.default
                    default = d if d is None or isinstance(d, str) else d()
                    idle = None if os.environ.get("STRATA_DB_IDLE_IN_TRANSACTION_S") else REQUEST_IDLE_IN_TRANSACTION_S
                    self._engine = self.project.open(self.url, default=default, idle_in_transaction_s=idle)
        return self._engine

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None


def add_database(
    app: FastAPI, project: Project, *, url: str | None = None, default: str | Callable[[], str] | None = None
) -> Database:
    """Hold the app's database on `app.state` for `DbSession`, and dispose it when the server stops (wrapping the
    app's own lifespan, which still runs). `url` overrides the configured one (a test); `default` is used when
    nothing is configured (see `config.local_url`). Returns the `Database`, also reachable as `database(app)`."""
    holder = Database(project, url, default)
    setattr(app.state, STATE, holder)
    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(a: Any) -> AsyncGenerator[Any]:
        try:
            async with inner(a) as state:
                yield state
        finally:
            holder.close()

    app.router.lifespan_context = lifespan
    app.add_exception_handler(PoolTimeout, _busy)  # pyright: ignore[reportArgumentType] - Starlette types it as Exception
    return holder


def _busy(_request: Request, _e: Exception) -> JSONResponse:
    """No connection came free in the pool's wait: 503, so the page says the server is busy and may try again."""
    body = ErrorBody(
        detail="The database is busy: no connection came free in time. Try again in a moment.", payload=None
    )
    return JSONResponse(body.model_dump(mode="json"), status_code=503, headers={"Retry-After": "2"})


def database(app: FastAPI) -> Database:
    """The `Database` `add_database` put on the app (RuntimeError, naming the call, when there is none)."""
    holder = getattr(app.state, STATE, None)
    if not isinstance(holder, Database):
        raise RuntimeError("no database on this app: call strata_python.db.web.add_database(app, project) first")
    return holder


def db_session(request: Request) -> Iterator[Session]:
    """A Session on the app's database for one request, closed afterwards (commit yourself: `db.commit()`)."""
    with Session(database(request.app).engine()) as s:
        yield s


DbSession = Annotated[Session, Depends(db_session)]
"""A route parameter typed `DbSession` gets a session for that request."""
