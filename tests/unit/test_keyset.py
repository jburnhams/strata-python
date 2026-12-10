import sqlite3

import pytest

from strata_python import keyset

ROWS = [("a", 5), ("b", 500), ("c", 50), ("d", None), ("e", 50), ("f", 5)]
KEY = "COALESCE({}.views, -1)"


def page_through(way: keyset.Way, size: int) -> list[str]:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE videos (id TEXT PRIMARY KEY, views INTEGER)")
    con.executemany("INSERT INTO videos VALUES (?, ?)", ROWS)
    got: list[str] = []
    last: str | None = None
    while True:
        where, args = ("1 = 1", []) if last is None else keyset.after(KEY, way, last, table="videos", row="v")
        sql = f"SELECT v.id FROM videos v WHERE {where} ORDER BY {keyset.order_by(KEY, way, row='v')} LIMIT ?"
        ids = [r[0] for r in con.execute(sql, [*args, size])]
        got += ids
        if len(ids) < size:
            return got
        last = ids[-1]


@pytest.mark.parametrize("size", [1, 2, 4, 6, 7])
def test_every_row_once_in_order_whatever_the_page_size(size: int):
    assert page_through("DESC", size) == ["b", "e", "c", "f", "a", "d"]  # ties by id, descending; unknown last
    assert page_through("ASC", size) == [
        "d",
        "a",
        "f",
        "c",
        "e",
        "b",
    ]  # unknown (-1) first here: the app picks the fill per way


def test_the_sql_and_its_arguments():
    sql, args = keyset.after("{}.n", "DESC", 7, table="things", row="x", id_col="pk", marker="%s")
    assert sql == (
        "(x.n < (SELECT a.n FROM things a WHERE a.pk = %s) OR (x.n = (SELECT a.n FROM things a WHERE a.pk = %s) AND x.pk < %s))"
    )
    assert args == [7, 7, 7]
    assert keyset.order_by("{}.n", "ASC", row="x", id_col="pk") == "x.n ASC, x.pk ASC"


def test_a_cursor_row_that_has_gone_ends_the_list():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id TEXT PRIMARY KEY, n INTEGER)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [("a", 1), ("b", 2)])
    where, args = keyset.after("{}.n", "ASC", "gone", table="t")
    assert con.execute(f"SELECT t.id FROM t WHERE {where}", args).fetchall() == []


def test_integer_ids_page_through_and_a_bad_way_is_refused():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(i, i % 3) for i in range(1, 8)])
    got: list[int] = []
    last: int | None = None
    while True:
        where, args = ("1 = 1", []) if last is None else keyset.after("{}.n", "DESC", last, table="t")
        ids = [
            r[0]
            for r in con.execute(
                f"SELECT t.id FROM t WHERE {where} ORDER BY {keyset.order_by('{}.n', 'DESC')} LIMIT 2", args
            )
        ]
        got += ids
        if len(ids) < 2:
            break
        last = ids[-1]
    assert got == [5, 2, 7, 4, 1, 6, 3]  # n = 2, 2, then 1s, then 0s: ties by id descending
    for bad in ("desc", "DESC; DROP TABLE t"):
        with pytest.raises(ValueError, match="way must be"):
            keyset.order_by("{}.n", bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="way must be"):
            keyset.after("{}.n", bad, 1, table="t")  # type: ignore[arg-type]
