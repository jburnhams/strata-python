"""groups: bands name numbers by where they fall, and aggregate counts and sums rows per group in first-seen order."""

import pytest

from strata_python import groups


def test_bands_name_the_numbers_between_their_edges():
    b = groups.Bands([1_000, 10_000, 100_000])
    assert b.labels == ["under 1 000", "1 000 to 9 999", "10 000 to 99 999", "100 000 and over"]
    assert [b.of(v) for v in (0, 999, 1_000, 9_999, 10_000, 100_000, 5_000_000)] == [
        "under 1 000",
        "under 1 000",
        "1 000 to 9 999",
        "1 000 to 9 999",
        "10 000 to 99 999",
        "100 000 and over",
        "100 000 and over",
    ]


def test_bands_take_their_own_labels_and_check_them():
    b = groups.Bands([5, 10], ["small", "middle", "large"])
    assert (b.of(4), b.of(5), b.of(10)) == ("small", "middle", "large")
    with pytest.raises(ValueError, match="one label per band"):
        groups.Bands([5, 10], ["only one"])
    with pytest.raises(ValueError, match="ascending"):
        groups.Bands([10, 5])
    assert groups.Bands([]).of(123) == "all"


def test_aggregate_counts_and_sums_per_key_in_first_seen_order():
    rows = [
        {"app": "scan", "cost": 0.5, "ok": True},
        {"app": "reels", "cost": 0.25, "ok": False},
        {"app": "scan", "cost": 1.0, "ok": True},
    ]
    out = groups.aggregate(
        rows,
        by={"app": lambda r: r["app"]},
        measures={"cost": lambda r: r["cost"], "failed": lambda r: 0 if r["ok"] else 1},
    )
    assert out == [
        {"app": "scan", "count": 2, "cost": 1.5, "failed": 0.0},
        {"app": "reels", "count": 1, "cost": 0.25, "failed": 1.0},
    ]


def test_aggregate_groups_by_several_keys_and_bands():
    bands = groups.Bands([1_000])
    rows = [{"m": "a", "n": 10}, {"m": "a", "n": 2_000}, {"m": "a", "n": 20}, {"m": "b", "n": 5}]
    out = groups.aggregate(rows, by={"m": lambda r: r["m"], "size": lambda r: bands.of(r["n"])})
    assert [(g["m"], g["size"], g["count"]) for g in out] == [
        ("a", "under 1 000", 2),
        ("a", "1 000 and over", 1),
        ("b", "under 1 000", 1),
    ]


def test_fractional_edges_say_under_the_upper_edge():
    b = groups.Bands([1.5, 2.5])
    assert b.labels == ["under 1.5", "1.5 to under 2.5", "2.5 and over"]
    assert b.of(2.0) == "1.5 to under 2.5"


def test_aggregate_refuses_count_and_names_used_twice():
    rows = [{"k": "a", "v": 1}]
    with pytest.raises(ValueError, match="'count'"):
        groups.aggregate(rows, by={"k": lambda r: r["k"]}, measures={"count": lambda r: 1})
    with pytest.raises(ValueError, match="'count'"):
        groups.aggregate(rows, by={"count": lambda r: r["k"]})
    with pytest.raises(ValueError, match="k"):
        groups.aggregate(rows, by={"k": lambda r: r["k"]}, measures={"k": lambda r: r["v"]})


def test_aggregate_without_keys_is_one_group_and_empty_input_is_zero():
    assert groups.aggregate([{"x": 2}, {"x": 3}], by={}, measures={"x": lambda r: r["x"]}) == [{"count": 2, "x": 5.0}]
    assert groups.aggregate([], by={}, measures={"x": lambda r: r["x"]}) == [{"count": 0, "x": 0.0}]
    assert groups.aggregate([], by={"k": lambda r: r["k"]}) == []
