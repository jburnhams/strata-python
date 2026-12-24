"""The drawn rounds take bounds, so a template can make an easy step that still varies (authoring, 2026-12-24)."""

import random
from typing import Any

from strata_python.maths.interactions import HeardCountGenerator, MarkCorrectGenerator, RoundRouteGenerator
from strata_python.maths.own_sort import OwnSortGenerator


def _questions(generator: Any, **params: Any) -> list[Any]:
    p = generator.params_model(**params)
    return [generator.question(p, random.Random(seed)) for seed in range(40)]  # noqa: S311 - a seeded round, not a secret


def test_heard_counts_stay_in_their_bounds() -> None:
    drawn = _questions(HeardCountGenerator(), count_min=2, count_max=5, change_max=0)
    assert {q.count for q in drawn} == {2, 3, 4, 5}
    assert {q.change for q in drawn} == {0}
    assert any(q.change for q in _questions(HeardCountGenerator(), count_min=1, count_max=3, change_max=2))


def test_statements_stay_within_the_top_number() -> None:
    for q in _questions(MarkCorrectGenerator(), number_max=10, statements=2, operations=["+", "-"], signs=["="]):
        assert len(q.statements) == 2
        assert all(0 <= s.value <= 10 and s.left[0] <= 10 and s.sign == "=" for s in q.statements)


def test_a_route_map_has_the_places_and_lengths_asked_for() -> None:
    for places in range(2, 7):
        (q, *_) = _questions(RoundRouteGenerator(), places=places, road_min=1, road_max=4)
        assert len(q.nodes) == places + 1
        assert all(1 <= e.m <= 4 for e in q.edges)


def test_drawn_sorting_cards_take_a_size_and_a_number_of_ways() -> None:
    for per_group in (1, 2, 4):
        for q in _questions(OwnSortGenerator(), per_group=per_group, ways=1):
            assert (len(q.cards), q.ways) == (4 * per_group, 1)
