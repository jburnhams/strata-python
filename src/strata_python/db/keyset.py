"""Cursor paging under any sort, for SQLAlchemy: the Page of a list the reader sorts, whatever the key.

    from strata_python.db import keyset

    key = func.coalesce(Video.views, -1)                       # the app's own sort key (NULLs filled, see below)
    page = keyset.page(
        db, select(Video).where(Video.channel == channel),     # the app's filters
        key=key, id_col=Video.id, descending=True,
        cursor=after, limit=limit, make=lambda row: VideoOut.of(row[0]), id_of=lambda v: v.id,
    )                                                           # a contracts.Page: items, next, total

The ORM twin of `strata_python.keyset` (raw SQL text, found in Tubes' search): the same cursor, the id of the last row, whatever the
sort, so a client changing the sort never rebuilds it and an app can switch from one to the other. The next page is the rows after
the cursor's row in the order `(key, id)`, and the cursor row's own key is read from the table by its id (a scalar subquery), not
carried in the cursor, so a key that changed since the page was served still pages in the order the list is in now.

A key that can be NULL is wrapped by the app so unknown values sort last in both directions (`COALESCE(views, -1)` descending): a bare
NULL compares as unknown and would drop rows from the pages. A key read through a join (a sum over another table) says where to read it
from with `source`, because the cursor row's key is read by a query of its own. Needs the `[db]` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from sqlalchemy import ColumnElement, FromClause, and_, or_, select
from sqlalchemy.orm import Session

from strata_python.contracts import Page

T = TypeVar("T")


def order_by(
    key: ColumnElement[Any], id_col: ColumnElement[Any], *, descending: bool
) -> tuple[ColumnElement[Any], ...]:
    """The ORDER BY list: the sort key, then the id the same way, so ties are stable and the cursor's place is exact."""
    return (key.desc(), id_col.desc()) if descending else (key.asc(), id_col.asc())


def after(
    key: ColumnElement[Any],
    id_col: ColumnElement[Any],
    after_id: Any,
    *,
    descending: bool,
    source: FromClause | None = None,
) -> ColumnElement[bool]:
    """The condition for the rows after the row `after_id` in the order of `order_by`.

    The cursor row's key is read by a scalar subquery on `source` (default: the key's and id's own table), kept uncorrelated so its
    tables are its own even when the outer query reads the same ones. A cursor whose row has since gone leaves an empty subquery, which
    compares as unknown: the list ends there, as `strata_python.keyset.after` does."""
    inner = select(key)
    if source is not None:
        inner = inner.select_from(source)
    last = inner.where(id_col == after_id).correlate(None).scalar_subquery()
    if descending:
        return or_(key < last, and_(key == last, id_col < after_id))
    return or_(key > last, and_(key == last, id_col > after_id))


def page[T](
    s: Session,
    query: Any,
    *,
    key: ColumnElement[Any],
    id_col: ColumnElement[Any],
    descending: bool,
    cursor: str | None = None,
    limit: int,
    make: Callable[[Any], T],
    id_of: Callable[[T], int | str],
    source: FromClause | None = None,
    total: int | None = None,
    parse_id: Callable[[str], Any] = int,
) -> Page[T]:
    """One page of `query` (a `select` with the app's filters) in `(key, id)` order after the cursor `cursor`, as a `Page`.

    `make` turns a result row into an item and `id_of` reads its id back for the next cursor, which is set only when another row
    follows (one extra row is read to know). `parse_id` turns the cursor text into the id's type (int by default); a cursor that does
    not parse raises `ValueError`, for the route to answer 400. Any ORDER BY already on `query` is replaced by the keyset order. `total`, when the app counted, goes into the page."""
    if cursor is not None:
        query = query.where(after(key, id_col, parse_id(cursor), descending=descending, source=source))
    rows = list(
        s.execute(query.order_by(None).order_by(*order_by(key, id_col, descending=descending)).limit(limit + 1)).all()
    )
    items = [make(r) for r in rows[:limit]]
    nxt = str(id_of(items[-1])) if len(rows) > limit and items else None
    return Page(items=items, next=nxt, total=total)


__all__ = ["after", "order_by", "page"]
