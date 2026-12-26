"""`strata.maths.equation_from_picture@1`: the spec's examples and acceptance checks."""

# ruff: noqa: RUF001, PT018, SIM905
# Real minus signs, compact compound asserts and token strings are the point here.

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.equation_from_picture import (
    EquationFromPictureGenerator,
    EquationGeneratorParams,
    EquationPictureParams,
    accepts,
    all_sentences,
    build_stimulus,
    check_equation_from_picture,
    example,
    required,
    slot_feedback,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = EquationFromPictureGenerator()
FREE = {"template": ["_"] * 5}


def P(**kw: Any) -> EquationPictureParams:
    return EquationPictureParams.model_validate(kw)


def family() -> EquationPictureParams:
    return P(
        mode="family",
        scene=[{"id": "r", "kind": "ball", "count": 2}, {"id": "b", "kind": "ball", "count": 3}],
        partitions=[[["r"], ["b"]]],
        require={"add": 2, "sub": 2},
        slots=[FREE] * 4,
    )


def change() -> EquationPictureParams:
    return P(
        mode="change",
        scene=[{"id": "a", "kind": "apple", "count": 4}, {"id": "g", "kind": "apple", "count": 3}],
        removed="g",
        slots=[{"template": ["7", "−", "_", "=", "_"]}],
        require={"sub": 1},
    )


def s(*sentences: str) -> dict[str, Any]:
    return {"sentences": [x.split() for x in sentences]}


def test_worked_family() -> None:
    p = family()
    assert accepts(p, s("2 + 3 = 5", "3 + 2 = 5", "5 − 2 = 3", "5 − 3 = 2"))
    assert accepts(p, s("5 = 2 + 3", "3 + 2 = 5", "5 - 2 = 3", "2 = 5 - 3"))
    wrong = s("2 + 3 = 5", "4 + 1 = 5")
    assert check_equation_from_picture(p, wrong).reason == "not_in_picture"
    assert slot_feedback(p, wrong)[:2] == [("correct", ""), ("wrong", "Which things in the picture is that?")]


def test_repeats_and_false_and_malformed() -> None:
    p = family()
    assert check_equation_from_picture(p, s("2 + 3 = 5", "5 = 2 + 3")).reason == "repeat"
    assert check_equation_from_picture(p, s("2 + 3 = 6")).reason == "false_equation"
    half = check_equation_from_picture(p, s("2 + 3 = 5", "3 + 2 = 5"))
    assert half.reason == "incomplete" and half.score == 0.5
    for bad in (None, 3, {}, {"sentences": 1}, {"sentences": [1]}, {"sentences": [["2"]]}, {"sentences": [[True]]}):
        assert accepts(p, bad) is False
    assert accepts(p, {"sentences": [["1"] * 10000]}) is False
    empties: list[list[str]] = [[]] * 10
    assert accepts(p, {"sentences": empties}) is False


def test_worked_change() -> None:
    p = change()
    assert accepts(p, s("7 − 3 = 4"))
    assert accepts(p, s("7 − 4 = 3"))
    assert check_equation_from_picture(p, s("7 − 2 = 5")).reason == "not_in_picture"
    assert check_equation_from_picture(p, s("4 + 3 = 7")).reason == "wrong_form"
    assert example(p)["sentences"][0][0] == "7"


def test_removed_without_change_mode_wants_what_is_left() -> None:
    p = P(
        mode="fixed",
        scene=[{"id": "a", "kind": "duck", "count": 4}, {"id": "g", "kind": "duck", "count": 3}],
        removed="g",
        slots=[{"template": ["_", "−", "_", "=", "_"]}],
    )
    assert accepts(p, s("7 − 3 = 4"))
    assert not accepts(p, s("7 − 4 = 3"))


def test_doubles_cap_and_zero_part() -> None:
    p = family().model_copy(
        update={
            "scene": P(
                mode="family",
                scene=[{"id": "r", "kind": "ball", "count": 3}, {"id": "b", "kind": "ball", "count": 3}],
                partitions=[[["r"], ["b"]]],
                slots=[FREE] * 4,
            ).scene
        }
    )
    assert (required(p).add, required(p).sub) == (1, 1)
    assert accepts(p, s("3 + 3 = 6", "6 − 3 = 3"))
    zero = P(
        mode="family",
        scene=[{"id": "r", "kind": "egg", "count": 0}, {"id": "b", "kind": "egg", "count": 2}],
        partitions=[[["r"], ["b"]]],
        slots=[FREE] * 4,
    )
    assert accepts(zero, s("0 + 2 = 2", "2 + 0 = 2", "2 − 0 = 2", "2 − 2 = 0"))


def test_open_regroupings() -> None:
    p = P(
        mode="open",
        scene=[
            {"id": "a", "kind": "car", "count": 6},
            {"id": "b", "kind": "car", "count": 2},
            {"id": "c", "kind": "car", "count": 4},
        ],
        partitions=[[["a"], ["b", "c"]], [["a", "b"], ["c"]]],
        slots=[{"template": ["_"] * 7}] * 3,
    )
    assert accepts(p, s("6 + 2 + 4 = 12"))
    assert accepts(p, s("6 + 6 = 8 + 4"))
    assert accepts(p, s("12 − 6 = 6"))
    assert not accepts(p, s("7 + 5 = 12"))
    assert not accepts(p, s("2 + 2 + 2 + 2 + 2 + 2 = 12"))
    assert required(p).min == 1
    assert check_equation_from_picture(p, s("6 + 6 = 12", "1 + 11 = 12")).reason == "not_in_picture"


def test_as_drawn_order() -> None:
    p = P(
        mode="fixed",
        order="as_drawn",
        scene=[{"id": "l", "kind": "fish", "count": 2}, {"id": "r", "kind": "fish", "count": 5}],
        partitions=[[["r"], ["l"]]],
        slots=[{"template": ["_", "+", "_", "=", "_"]}],
    )
    assert accepts(p, s("2 + 5 = 7"))
    assert not accepts(p, s("5 + 2 = 7"))


def test_worked_example_slot_cannot_be_repeated() -> None:
    p = P(
        mode="family",
        scene=[{"id": "r", "kind": "ball", "count": 2}, {"id": "b", "kind": "ball", "count": 3}],
        partitions=[[["r"], ["b"]]],
        slots=[{"template": ["2", "+", "3", "=", "5"]}, FREE, FREE],
        require={"min": 2},
    )
    assert check_equation_from_picture(p, {"sentences": [[], "2 + 3 = 5".split()]}).reason == "repeat"
    assert accepts(p, {"sentences": [[], "3 + 2 = 5".split(), "5 − 2 = 3".split()]})


def test_symbol() -> None:
    p = P(
        mode="fixed",
        scene=[{"id": "l", "kind": "block", "count": 3}, {"id": "r", "kind": "block", "count": 5}],
        partitions=[[["l"], ["r"]]],
        symbols={"box": 5},
        slots=[{"template": ["_", "+", "_", "=", "_"]}],
    )
    assert accepts(p, s("3 + box = 8"))
    assert "box" in build_stimulus(p)["tiles"]
    assert "symbols" not in build_stimulus(p)


@pytest.mark.parametrize(
    "bad",
    [
        {"partitions": []},
        {"partitions": [[["r"], ["r"]]]},
        {"partitions": [[["zz"], ["r"]]]},
        {"removed": "zz"},
        {"mode": "change"},
        {"slots": []},
        {"slots": [{"template": ["2", "+", "3", "=", "5"]}]},
        {"slots": [{"template": ["99", "_"]}]},
        {"scene": [{"id": "r", "kind": "ball", "count": 21}]},
        {"symbols": {"=": 1}},
    ],
)
def test_invalid_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**{**family().model_dump(), **bad})


def test_stimulus_draws_items_and_no_totals() -> None:
    stimulus = build_stimulus(family())
    nodes = stimulus["scene"]["nodes"]
    assert len([n for n in nodes if n["type"] == "object"]) == 5
    assert not any(ch.isdigit() for ch in stimulus["alt"] + stimulus["instruction"])
    crossed = build_stimulus(change())
    assert len([n for n in crossed["scene"]["nodes"] if n["type"] == "line"]) == 3


def test_seed_sweep() -> None:
    for mode in ("fixed", "family", "open", "change"):
        for total in (10, 20):
            params = EquationGeneratorParams.model_validate({"mode": mode, "max_total": total})
            for seed in range(100):
                built = GEN.generate(
                    VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
                    random.Random(seed),
                )  # fmt: skip
                item = EquationPictureParams.model_validate(built.key["item"])
                assert accepts(item, example(item)), (mode, seed)
                assert GEN.verify_round(built, built.key) == []
                assert all_sentences(item)
                samples = GEN.sample_responses(built, built.key)
                assert all(GEN.check(built.key, v).correct for v in samples.valid)
                assert not any(GEN.check(built.key, v).correct for v in samples.invalid)
                for trap in samples.traps:
                    assert GEN.check(built.key, trap.response).reason == trap.misconception


def test_deterministic_and_authored_item() -> None:
    params = EquationGeneratorParams(item=family())
    step = Step(label="s", scaffolding="independent")
    a = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(1))
    b = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(2))
    assert a.stimulus == b.stimulus


def test_a_blank_left_in_a_templated_sentence_is_incomplete_not_invalid() -> None:
    step = Step(label="s", scaffolding="independent")
    params = EquationGeneratorParams.model_validate({"mode": "family", "max_total": 10})
    for seed in range(200):
        built = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
        item = EquationPictureParams.model_validate(built.key["item"])
        if any("_" in slot.template for slot in item.slots):
            break
    else:
        raise AssertionError("no templated round in 200 seeds")
    blanks = {"sentences": [list(slot.template) for slot in item.slots]}
    assert GEN.check(built.key, blanks).reason == "incomplete"
    assert all(status != "wrong" for status, _ in slot_feedback(item, blanks))


def _picture(a: int, b: int, slots: list[list[str]]) -> dict[str, object]:
    return {
        "mode": "fixed",
        "scene": [{"id": "a", "kind": "duck", "count": a}, {"id": "b", "kind": "duck", "count": b}],
        "partitions": [[["a"], ["b"]]],
        "slots": [{"template": t} for t in slots],
    }


def test_nothing_left_to_ask_is_rejected() -> None:
    data = _picture(1, 1, [["1", "+", "1", "=", "2"], ["2", "-", "1", "=", "1"], ["_"] * 5])
    with pytest.raises(ValueError, match="no sentence left"):
        EquationPictureParams.model_validate(data)


def test_large_numbers_get_tiles_and_fixed_slots_get_their_facts() -> None:
    big = EquationPictureParams.model_validate(_picture(11, 12, [["_"] * 5]))
    assert "23" in build_stimulus(big)["tiles"]
    p = EquationPictureParams.model_validate(_picture(2, 3, [["_"] * 5, ["2", "+", "3", "=", "_"]]))
    assert accepts(p, example(p))
    assert all(example(p)["sentences"])


def test_false_trap_keeps_printed_tiles() -> None:
    p = EquationPictureParams.model_validate(_picture(2, 3, [["_", "+", "_", "=", "5"]]))
    gen = EquationFromPictureGenerator()
    key = {"item": p.model_dump(mode="json")}
    traps = gen.sample_responses(None, key).traps  # type: ignore[arg-type]
    assert [gen.check(key, t.response).reason for t in traps] == [t.misconception for t in traps]
    assert len(traps) == 2


def test_a_take_away_is_one_set_and_its_model_answer_takes_the_crossed_out_things() -> None:
    from strata_python.maths import equation_from_picture as e

    p = e.EquationPictureParams.model_validate(
        {
            "mode": "change",
            "scene": [{"id": "left", "kind": "leaf", "count": 1}, {"id": "gone", "kind": "leaf", "count": 5}],
            "removed": "gone",
            "slots": [{"template": ["_", e.MINUS, "_", "=", "_"]}],
        }
    )
    assert e.example(p) == {"sentences": [["6", e.MINUS, "5", "=", "1"]]}
    nodes = e._draw(p).model_dump()["nodes"]
    assert len({n["at"][1] for n in nodes}) == 1
