"""Spec clauses the first build of the MEP components missed (manipulatives, part-whole, coin-model, pattern-continue)."""

import random

import pytest

from strata_python import manipulatives as m
from strata_python.maths import coin_model as coin
from strata_python.maths import part_whole as pw
from strata_python.maths import pattern_continue as pc

# ---------------------------------------------------------------- part-whole


def test_an_open_column_takes_any_true_sum() -> None:
    p = pw.PartWholeParams.model_validate({"mode": "share", "rows": [{"whole": None, "parts": [None, None]}]})
    assert pw.check_part_whole(p, {"rows": [[3, 4, 7]]}).correct
    assert pw.check_part_whole(p, {"rows": [[3, 4, 8]]}).reason == "wrong_total"
    assert pw.check_part_whole(p, {"rows": [[3, 4]]}).reason == "wrong_length"
    assert pw.accepts(p, pw.example(p))
    assert pw.feedback(p, {"rows": [[3, 4, 8]]}) == [("wrong", "3 and 4 make 7, we need 8")]


def test_an_open_column_keeps_its_given_part() -> None:
    p = pw.PartWholeParams.model_validate({"mode": "share", "rows": [{"whole": None, "parts": [5, None]}]})
    assert pw.check_part_whole(p, {"rows": [[4, 1, 5]]}).reason == "given_changed"
    assert pw.accepts(p, pw.example(p))


def test_named_boxes_are_sent_and_counted() -> None:
    row = {"whole": 8, "parts": [None, None], "names": ["Part A", "Part B"]}
    p = pw.PartWholeParams.model_validate({"mode": "share", "rows": [row]})
    assert pw._stimulus(p)["rows"][0]["names"] == ["Part A", "Part B"]  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="one name"):
        pw.PartWholeParams.model_validate({"mode": "share", "rows": [row | {"names": ["Part A"]}]})


# ---------------------------------------------------------------- coin-model


@pytest.mark.parametrize("task", ["move", "left"])
def test_generated_change_has_a_total_from_8_to_20(task: coin.Task) -> None:
    for seed in range(300):
        p = coin._make(task, random.Random(seed))  # noqa: S311  # pyright: ignore[reportPrivateUsage]
        assert 8 <= p.total_all <= 20
        assert p.paid is not None
        assert 2 <= p.paid <= p.total_all


# ---------------------------------------------------------------- manipulatives


def _eggs() -> m.ManipulativesSpec:
    return m.ManipulativesSpec.model_validate(
        {
            "items": [{"kind": k} for k in ("egg", "egg-red", "egg-blue")],
            "zones": [{"id": "e", "preset": {"egg": 4}, "paint": ["egg-red", "egg-blue"], "dot_strip": True}],
            "rules": [{"relation": {"a": {"zone": "e", "kind": "egg-red"}, "op": "=", "b": {"zone": "e", "kind": "egg-blue"}}},
                      {"count": {"zone": "e", "kind": "egg", "eq": 0}}],
        }
    )  # fmt: skip


def test_colouring_swaps_kinds_but_never_how_many() -> None:
    spec = _eggs()
    assert m.grade(spec, {"zones": {"e": {"egg-red": 2, "egg-blue": 2}}}).verdict.correct
    assert m.grade(spec, {"zones": {"e": {"egg-red": 3, "egg-blue": 3}}}).verdict.reason == "preset_removed"
    state = m.replay(spec, [{"action": "colour", "target": {"zone": "e"}, "item": "egg-red-1", "replaces": "egg"}])
    assert state.zones["e"] == {"egg": 3, "egg-red": 1}


def test_paint_and_strip_are_sent_only_when_used() -> None:
    assert m.stimulus(_eggs())["zones"][0]["paint"] == ["egg-red", "egg-blue"]
    plain = m.ManipulativesSpec.model_validate({"items": [{"kind": "egg"}], "zones": [{"id": "z"}]})
    assert "paint" not in m.stimulus(plain)["zones"][0]
    assert "dot_strip" not in m.stimulus(plain)["zones"][0]


def test_an_unknown_paint_is_refused() -> None:
    with pytest.raises(ValueError, match="paints an unknown kind"):
        m.ManipulativesSpec.model_validate({"items": [{"kind": "egg"}], "zones": [{"id": "z", "paint": ["x"]}]})


def test_manipulatives_feedback_names_the_rule_and_the_zone() -> None:
    spec = m.ManipulativesSpec.model_validate(
        {"items": [{"kind": "egg"}], "zones": [{"id": "z"}], "rules": [{"count": {"zone": "z", "eq": 3}}]}
    )
    out = m.feedback(spec, {"zones": {"z": {"egg": 1}}})
    assert out["item_statuses"] == ["wrong"]
    assert out["item_messages"] == ["This group must have 3. It has 1."]


def test_sticks_feedback_shows_the_statement_as_read() -> None:
    from strata_python.maths.manipulatives import matchstick_board

    spec = matchstick_board("X-I=XII")
    assert spec.sticks is not None
    assert m.feedback(spec, {"sticks": list(spec.sticks.preset)})["item_messages"][0] == "You made X-I=XII."


# ---------------------------------------------------------------- pattern-continue


def _attributes(params: pc.PatternContinueParams) -> set[str]:
    assert params.rows is not None
    items = [i for i in params.rows[0].unit if i is not None]
    return {name for name in ("token", "shape", "colour") if len({getattr(i, name) for i in items}) > 1}


def test_easy_levels_vary_one_attribute_and_level_3_sometimes_two() -> None:
    two = 0
    for seed in range(200):
        for level in (1, 2, 3):
            p = pc._generated_rows(pc.PatternContinueParams(level=level), random.Random(seed))  # noqa: S311  # pyright: ignore[reportPrivateUsage]
            assert p.rows is not None
            assert pc.check_pattern(p, {"rows": pc.expected_rows(p)}).correct
            varied = _attributes(p)
            if level < 3:
                assert varied <= {"token", "shape"} or varied <= {"token", "colour"}
            elif {"shape", "colour"} <= varied:
                two += 1
    assert two > 20


def test_pattern_feedback_points_at_the_first_wrong_slot_and_says_the_unit() -> None:
    p = pc.PatternContinueParams.model_validate(
        {"rows": [{"unit": [{"token": "red"}, {"token": "blue"}], "shown": 4, "ask": 3}]}
    )
    out = pc.feedback(p, {"rows": [["red", "red", "red"]]})
    assert out["item_statuses"] == [None, "wrong"]
    assert out["item_messages"] == ["Say it with me: red, blue\u2026"]
    assert pc.feedback(p, {"rows": [["red", "blue", "red"]]}) == {"item_statuses": [], "item_messages": []}


def test_open_feedback_asks_for_the_rule() -> None:
    p = pc.PatternContinueParams.model_validate(
        {
            "mode": "open",
            "rows": [{"shown": 0, "ask": 4}],
            "bank": [{"token": "a"}, {"token": "b"}],
            "open": {},
        }
    )
    assert pc.feedback(p, {"rows": [["a", "a", "b", "a"]]})["item_messages"] == ["What is your rule?"]


def test_shares_go_into_two_or_three_boxes_and_the_witness_passes() -> None:
    from strata_python.maths.manipulatives import _generate  # pyright: ignore[reportPrivateUsage]

    boxes: set[int] = set()
    for seed in range(200):
        spec, witness, _ = _generate("share", random.Random(seed))  # noqa: S311
        boxes.add(len(spec.zones))
        assert m.grade(spec, witness).verdict.correct
    assert boxes == {2, 3}
