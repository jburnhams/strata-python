"""strata_python.db.keyset on real SQLite files and a real throwaway Postgres: every row once and in order whatever the sort, the page size
and the way; unknown keys last; a key read through a join; a row added or gone while paging; the Page's cursor."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import ForeignKey, MetaData, String, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, MappedAsDataclass, Session, mapped_column

from strata_python.db import NAMING_CONVENTION, guard, keyset, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine

PG = os.environ.get("STRATA_TEST_PG") == "1" or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
PG = PG or bool(os.environ.get(guard.TEST_ADMIN_URL))
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


class Base(MappedAsDataclass, DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Video(Base):
    __tablename__ = "videos"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(40))
    views: Mapped[int | None] = mapped_column(default=None)  # NULL: unknown


class Watch(Base):
    __tablename__ = "watches"
    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"))
    seconds: Mapped[int]


# ids 1..6 by title a..f; views with ties and one unknown
ROWS = [("a", 5), ("b", 500), ("c", 50), ("d", None), ("e", 50), ("f", 5)]


@pytest.fixture(params=BACKENDS)
def engine(request: pytest.FixtureRequest) -> Iterator[Engine]:
    with scratch_database(request.param == "postgres") as url:
        eng = scratch_engine(url)
        Base.metadata.create_all(eng)
        with Session(eng) as s:
            s.add_all([Video(id=i + 1, title=t, views=v) for i, (t, v) in enumerate(ROWS)])
            s.add_all(
                [
                    Watch(id=1, video_id=1, seconds=30),
                    Watch(id=2, video_id=1, seconds=40),
                    Watch(id=3, video_id=4, seconds=5),
                ]
            )
            s.commit()
        try:
            yield eng
        finally:
            eng.dispose()


KEY = func.coalesce(Video.views, -1)


def walk(s: Session, *, descending: bool, size: int, key=KEY, query=None, source=None) -> list[str]:  # type: ignore[no-untyped-def]
    got: list[str] = []
    cursor: str | None = None
    for _ in range(20):
        p = keyset.page(
            s, query if query is not None else select(Video.title, Video.id), key=key, id_col=Video.id, descending=descending,
            cursor=cursor, limit=size, make=lambda r: (r[0], r[1]), id_of=lambda it: it[1], source=source,
        )  # fmt: skip
        got += [t for t, _ in p.items]
        cursor = p.next
        if cursor is None:
            return got
    raise AssertionError("never ended")


@pytest.mark.parametrize("size", [1, 2, 4, 6, 7])
def test_every_row_once_in_order_whatever_the_page_size(engine: Engine, size: int) -> None:
    with Session(engine) as s:
        assert walk(s, descending=True, size=size) == [
            "b",
            "e",
            "c",
            "f",
            "a",
            "d",
        ]  # ties by id, descending; unknown last
        assert walk(s, descending=False, size=size) == [
            "d",
            "a",
            "f",
            "c",
            "e",
            "b",
        ]  # the unknown (-1) first this way: the app picks the fill


def test_a_key_read_through_a_join_says_where_from(engine: Engine) -> None:
    watched = (
        select(Watch.video_id.label("vid"), func.sum(Watch.seconds).label("secs")).group_by(Watch.video_id).subquery()
    )
    source = Video.__table__.outerjoin(watched, watched.c.vid == Video.id)
    key = func.coalesce(watched.c.secs, 0)
    query = select(Video.title, Video.id).select_from(source)
    with Session(engine) as s:
        for size in (1, 2, 6):
            assert walk(s, descending=True, size=size, key=key, query=query, source=source) == [
                "a",
                "d",
                "f",
                "e",
                "c",
                "b",
            ]  # 70, 5, then 0s by id


def test_a_row_added_or_gone_while_paging_repeats_and_skips_nothing(engine: Engine) -> None:
    with Session(engine) as s:
        first = keyset.page(
            s,
            select(Video.title, Video.id),
            key=KEY,
            id_col=Video.id,
            descending=True,
            limit=2,
            make=lambda r: (r[0], r[1]),
            id_of=lambda it: it[1],
        )
        assert [t for t, _ in first.items] == ["b", "e"]
        s.add(Video(id=7, title="g", views=1000))  # would be first: a page after the cursor does not see it
        s.commit()
        second = keyset.page(
            s,
            select(Video.title, Video.id),
            key=KEY,
            id_col=Video.id,
            descending=True,
            limit=2,
            cursor=first.next,
            make=lambda r: (r[0], r[1]),
            id_of=lambda it: it[1],
        )
        assert [t for t, _ in second.items] == ["c", "f"]
        s.delete(s.get_one(Video, 5))  # the cursor's row is gone: the list ends there rather than guess
        s.commit()
        third = keyset.page(
            s,
            select(Video.title, Video.id),
            key=KEY,
            id_col=Video.id,
            descending=True,
            limit=2,
            cursor=first.next,
            make=lambda r: (r[0], r[1]),
            id_of=lambda it: it[1],
        )
        assert third.items == []
        assert third.next is None


def test_the_page_carries_the_cursor_only_when_another_row_follows_and_the_total(engine: Engine) -> None:
    with Session(engine) as s:
        p = keyset.page(
            s,
            select(Video.id),
            key=KEY,
            id_col=Video.id,
            descending=False,
            limit=6,
            make=lambda r: r[0],
            id_of=lambda i: i,
            total=6,
        )
        assert (len(p.items), p.next, p.total) == (6, None, 6)  # exactly a page: no next
        q = keyset.page(
            s,
            select(Video.id),
            key=KEY,
            id_col=Video.id,
            descending=False,
            limit=5,
            make=lambda r: r[0],
            id_of=lambda i: i,
        )
        assert q.next == str(q.items[-1])
        with pytest.raises(ValueError, match="invalid literal"):
            keyset.page(
                s,
                select(Video.id),
                key=KEY,
                id_col=Video.id,
                descending=False,
                limit=5,
                cursor="not-an-id",
                make=lambda r: r[0],
                id_of=lambda i: i,
            )


def test_an_existing_order_by_is_replaced(engine: Engine) -> None:
    with Session(engine) as s:
        query = select(Video.title, Video.id).order_by(Video.title.desc())  # would otherwise sort first
        got = keyset.page(
            s, query, key=KEY, id_col=Video.id, descending=True, limit=2, make=lambda r: r[0], id_of=lambda it: 0
        )
        assert got.items == ["b", "e"]  # the keyset order (views, then id), not title descending
