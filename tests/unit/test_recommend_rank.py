"""recommend.rank: mixing similarity, a search's closeness and desirability, and ordering a list."""

import pytest

from strata_python.recommend import rank


def test_match_scores_whole_words_phrase_and_how_much_of_the_title_they_are():
    q = rank.words("Shelf Building")
    assert q == ["shelf", "building"]
    assert rank.match(q, "Shelf building") == 1.0
    assert rank.match(q, "Building a wooden shelf") < rank.match(q, "Shelf building tips") < 1.0
    assert rank.match([], "x") == 0.0
    assert rank.match(q, None) == pytest.approx(0.0)
    assert rank.words(None) == []
    assert rank.with_match(1.0, 0.5, 0.5) == 0.75


def test_blend_scales_similarity_over_the_list():
    got = rank.blend({"a": 0.9, "b": 0.5}, {"a": 0.3, "b": 0.3, "c": 0.3}, 0.6)
    assert got["a"] - got["b"] == pytest.approx(0.6)
    assert got["c"] == got["b"]  # not listed: as far as the farthest
    assert rank.blend({}, {"a": 0.5}, 0.6)["a"] == pytest.approx(
        0.6 + 0.2
    )  # no spread of similarity: all alike, all full


def test_average_near_counts_a_missing_item_as_the_weakest_and_drops_seeds_and_copies():
    each = [{"x": 0.9, "y": 0.5, "s2": 0.8}, {"y": 0.8, "z": 0.6, "dup": 0.99}]
    got = rank.average_near(each, skip={"s2"}, copy_above=0.98)
    assert set(got) == {"x", "y", "z"}  # the seed, and the near copy of a seed, are not offered
    assert got["y"] == pytest.approx(0.65)
    assert rank.average_near([]) == {}
    assert "dup" in rank.average_near(each, skip={"s2"})


def test_spread_keeps_a_groups_own_order_and_lets_others_in_between():
    scores = {f"a{i}": 0.9 - i * 0.01 for i in range(6)} | {"b0": 0.5, "b1": 0.45}
    groups = {i: i[0] for i in scores}
    got = rank.order(rank.spread(scores, groups, 0.1))
    assert got.index("b0") < got.index("a5")
    assert [i for i in got if i[0] == "a"] == [f"a{i}" for i in range(6)]


def test_order_breaks_ties_by_the_later_key_then_id():
    assert rank.order({"a": 1, "b": 1, "c": 1}, {"a": "2026-01", "b": "2026-02", "c": "2026-02"}) == ["b", "c", "a"]
    assert rank.order({"b": 1, "a": 1}) == ["a", "b"]
