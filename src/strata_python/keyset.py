"""Keyset paging over any sort: the SQL for "the rows after this one" when the order is not the primary key's.

A list that pages by cursor (`contracts.Page`) never uses an offset, so rows added while a person pages do not repeat or
vanish. With a sort by date that is `(published, id) < (?, ?)`; with a sort by views or length the key is not in the
cursor, so it is read from the last row by its id in a subquery. That keeps the cursor one opaque id whatever the sort,
and a client changing the sort never has to rebuild it. Found in Tubes' search (sorts by date, views and length); the
two functions are the whole of it, so the app keeps its own list of sorts (names to SQL expressions) and its filters.

A key that can be NULL is wrapped by the app so unknown values sort last in both directions
(`COALESCE(v.views, -1)` descending, `COALESCE(v.duration, 1e12)` ascending): a bare NULL compares as unknown and would
drop rows from the pages. `key` is SQL the app wrote, never a client's text; ids go in as arguments.
"""

from __future__ import annotations

from typing import Literal, cast

Way = Literal["ASC", "DESC"]


def _checked(way: str) -> Way:
    """`way` as SQL, refused unless it is exactly ASC or DESC: it is interpolated, and the two functions must agree on it
    (a lower-case `desc` would order descending in one and page ascending in the other)."""
    if way not in ("ASC", "DESC"):
        raise ValueError(f"way must be 'ASC' or 'DESC', not {way!r}")
    return cast(Way, way)


def order_by(key: str, way: Way, *, row: str = "t", id_col: str = "id") -> str:
    """The ORDER BY list (without the words): the sort key, then the id the same way so ties are stable. `key` has `{}`
    where the row's alias goes (`COALESCE({}.views, -1)`)."""
    way = _checked(way)
    return f"{key.format(row)} {way}, {row}.{id_col} {way}"


def after(
    key: str,
    way: Way,
    after_id: str | int,
    *,
    table: str,
    row: str = "t",
    id_col: str = "id",
    marker: str = "?",
) -> tuple[str, list[str | int]]:
    """The WHERE condition and its arguments for the rows after `after_id` in that order, `(sql, args)`. The last row's
    key is read from `table` by id; a row that has since gone leaves an empty subquery, which compares as unknown and
    ends the list (the cursor's row is not there to continue from). `marker` is the driver's placeholder."""
    op = "<" if _checked(way) == "DESC" else ">"
    place = f"(SELECT {key.format('a')} FROM {table} a WHERE a.{id_col} = {marker})"  # noqa: S608 - the key and names are the app's own SQL, ids are arguments
    here = key.format(row)
    return f"({here} {op} {place} OR ({here} = {place} AND {row}.{id_col} {op} {marker}))", [
        after_id,
        after_id,
        after_id,
    ]
