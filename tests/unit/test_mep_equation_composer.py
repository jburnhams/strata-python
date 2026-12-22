"""The pupil's own number statements (MEP equation-composer spec): each table record passes its printed answer."""

# ruff: noqa: RUF001, S311
# Seeded on purpose: a round is repeatable.

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import scene
from strata_python.equations import parse_statement
from strata_python.maths._equation_composer import (
    ComposerParams,
    _number_word,
    check_composer,
    composer_feedback,
    composer_stimulus,
    example_composer,
)


def line(text: str) -> list[str]:
    out: list[str] = []
    for char in text:
        if char.isdigit() and out and out[-1].isdigit():
            out[-1] += char
        else:
            out.append("−" if char == "-" else char)
    return out


def sheet(**fields: Any) -> ComposerParams:
    return ComposerParams.model_validate({"slots": [{} for _ in range(4)]} | fields)


def groups(*counts: int, **kinds: str) -> list[dict[str, Any]]:
    return [{"id": f"g{i}", "kind": kinds.get("kind", "apple"), "count": n} for i, n in enumerate(counts)]


def verdict(p: ComposerParams, *lines: str, **extra: Any) -> Any:
    return check_composer(p, {"sentences": [line(t) for t in lines]} | extra)


DOMINO = {"scene": groups(1, 2), "relations": ["=", "<", ">"], "splits": True, "require": {"min": 3}}
GRID = [{"kind": "star", "row": r, "col": c} for r in range(5) for c in range(3)]
FRUIT = {"scene": groups(5, 4, 2), "removed": ["g0", "g1"]}
RECORDS: list[tuple[str, dict[str, Any], list[str], dict[str, Any]]] = [
    ("domino", DOMINO, ["1<2", "1+1=2", "2-1=1"], {}),
    ("pictures", {"scene": groups(3, 4, 3), "require": {"min": 1}}, ["3+4+3=10"], {}),
    ("pictures-four", {"scene": groups(1, 2, 3, 4)}, ["1+2+3+4=10"], {}),
    ("grid", {"items": GRID, "group_by": ["row", "col"], "operands_max": 8, "require": {"min": 2}},
     ["3+3+3+3+3=15", "5+5+5=15"], {}),
    ("expressions", {"scene": groups(2, 0), "form": "expression", "relations": [], "require": {"min": 1}},
     ["2+0"], {}),
    ("number-line", {"instruction": "12 and 4.", "facts": [[12, 4, 16], [8, 4, 12]], "require": {"add": 2, "sub": 2}},
     ["12+4=16", "16-4=12", "12-4=8", "8+4=12"], {}),
    ("fruit", FRUIT, ["11-5-4=2"], {}),
    ("heights", {"scene": groups(13, 15, 20), "relations": ["<"], "chain": True, "slots": [{}]}, ["13<15<20"], {}),
    ("printed-side", {"scene": groups(7, 5), "fixed_side": ["=", "12"]}, ["7+5"], {}),
    ("either-or", {"instruction": "12 and 4.", "facts": [[5, 2, 7]], "require": {"sub": 1}}, ["7-5=2"], {}),
]  # fmt: skip


@pytest.mark.parametrize(("name", "params", "lines", "extra"), RECORDS, ids=[r[0] for r in RECORDS])
def test_printed_answers_pass_and_so_does_the_example(
    name: str, params: dict[str, Any], lines: list[str], extra: dict[str, Any]
) -> None:
    p = sheet(**params)
    assert verdict(p, *lines, **extra).correct, composer_feedback(p, {"sentences": [line(t) for t in lines]})
    assert check_composer(p, example_composer(p)).correct
    assert ComposerParams.model_validate(p.model_dump(mode="json")) == p


@pytest.mark.parametrize(
    ("params", "text", "reason"),
    [
        (DOMINO, "2<1", "false_equation"),
        (DOMINO, "3=3", None),
        (DOMINO, "4<9", "not_in_picture"),
        ({"scene": groups(2, 3)}, "4+1=5", "not_in_picture"),
        ({"scene": groups(2, 3)}, "5=5", "not_in_picture"),
        ({"scene": groups(2, 3)}, "2+3<9", "invalid_value"),
        (FRUIT, "11-2-2=7", "not_in_picture"),
        ({"scene": groups(2, 3), "operands_max": 2}, "1+1+3=5", "too_many_operands"),
    ],
)
def test_true_but_unpictured_and_false_statements_fail(params: dict[str, Any], text: str, reason: str | None) -> None:
    got = verdict(sheet(**params), text)
    assert not got.correct
    if reason:
        assert got.reason == reason


def test_repeats_blanks_templates_and_requirements() -> None:
    p = sheet(scene=groups(2, 3), require={"min": 2})
    assert verdict(p, "2+3=5", "5=3+2").reason == "repeat"
    assert verdict(p, "2+3=5").reason == "incomplete"
    assert verdict(p, "2+3=5", "5-2=3", "").correct
    assert verdict(sheet(scene=groups(2, 3), require={"min": 2}, ordered=True), "2+3=5", "3+2=5").correct
    mirrored = sheet(scene=groups(2, 3), relations=["<", ">"], require={"min": 2})
    assert verdict(mirrored, "2<3", "3>2").reason == "repeat"
    fixed = sheet(scene=groups(2, 3), slots=[{"template": ["_", "-", "_", "=", "_"]}])
    assert verdict(fixed, "2+3=5").reason == "wrong_form"
    assert verdict(fixed, "5-3=2").correct
    assert check_composer(p, {"sentences": "2+3=5"}).reason == "invalid_value"
    assert check_composer(p, []).reason == "invalid_value"
    assert check_composer(p, {"sentences": [["=", "="]]}).reason == "invalid_value"


BALANCE = {"choose": {"values": [2, 5, 9], "left": [1, 1], "relation": "<", "right": ["?"]}, "relations": ["<", ">"]}


def test_a_hidden_number_is_chosen_first_and_used() -> None:
    p = sheet(**BALANCE, slots=[{}])
    assert verdict(p, "1+1<5", choices=[5]).correct
    assert verdict(p, "5>1+1", choices=[5]).correct
    assert verdict(p, "1+1<5").reason == "not_in_picture"
    assert verdict(p, "1+1<5", choices=[2]).reason == "not_in_picture"
    assert check_composer(p, example_composer(p)).correct


def test_each_panel_needs_its_own_statement() -> None:
    p = sheet(panels=[{"scene": groups(1, 2)}, {"scene": groups(4, 5)}], slots=[{}, {}])
    assert verdict(p, "1+2=3", "4+5=9").correct
    assert verdict(p, "1+2=3", "1+2=3").reason == "not_in_picture"
    assert verdict(p, "1+2=3").reason == "incomplete"
    assert check_composer(p, example_composer(p)).correct


def test_signs_between_neighbours_and_sentences_in_words() -> None:
    p = sheet(scene=groups(2, 5, 5), annotate="between", require={"min": 1})
    links = [["<", "3"], ["=", ""]]
    assert verdict(p, "2+5+5=12", links=links).correct
    assert verdict(p, "2+5+5=12", links=[["<", "2"], ["=", ""]]).reason == "incomplete"
    assert check_composer(p, example_composer(p)).correct
    said = sheet(scene=groups(10, 3), words=True)
    assert verdict(said, "10+3=13", words=["Ten and three are thirteen"]).correct
    assert verdict(said, "10+3=13", words=["ten and three are thirty"]).reason == "wrong_words"
    assert check_composer(said, example_composer(said)).correct


def test_the_stimulus_holds_no_count_or_grouping() -> None:
    for params in (
        DOMINO,
        FRUIT,
        BALANCE,
        {"instruction": "12 and 4.", "facts": [[5, 2, 7]]},
        {"items": GRID, "group_by": ["row"]},
    ):
        p = sheet(**params)
        stimulus = composer_stimulus(p, random.Random(1))
        text = json.dumps(stimulus)
        assert all(word not in text for word in ("partitions", "group_by", "removed", "facts", "count"))
        for panel in stimulus["panels"]:
            if panel["scene"]:
                assert scene.layout_problems(scene.Scene.model_validate(panel["scene"])) == []


def test_example_answers_pass_for_random_pictures() -> None:
    for seed in range(100):
        rng = random.Random(seed)
        counts = [rng.randint(1, 6) for _ in range(rng.randint(2, 4))]
        p = sheet(
            scene=groups(*counts),
            relations=rng.choice((["="], ["=", "<", ">"], ["<", ">"])),
            require={"min": rng.randint(1, 3)},
        )
        assert check_composer(p, example_composer(p)).correct, (counts, p.relations)


@pytest.mark.parametrize(
    "params",
    [
        {"scene": groups(2, 3), "facts": [[1, 1, 2]]},
        {"instruction": "12 and 4.", "facts": [[1, 1, 3]]},
        {"scene": groups(30, 40)},
        {"items": [{"kind": "star"}], "group_by": ["colour"]},
        {"scene": groups(2), "annotate": "between"},
        {"choose": {"values": [1, 2], "left": [5], "relation": "<", "right": ["?"]}},
    ],
)
def test_impossible_sheets_are_refused(params: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        sheet(**params)


def test_statements_parse() -> None:
    assert parse_statement(line("13<15<20")) is not None
    assert parse_statement(["1", "<"]) is None
    assert parse_statement(["1", "x", "2"]) is None


def test_identical_pictures_each_take_their_own_statement() -> None:
    p = sheet(panels=[{"scene": groups(2, 3)}, {"scene": groups(2, 3)}], slots=[{}, {}])
    assert check_composer(p, example_composer(p)).correct


def test_a_template_takes_the_statement_read_either_way() -> None:
    p = sheet(scene=groups(2, 3), slots=[{"template": ["_", "+", "_", "=", "_"]}])
    assert check_composer(p, example_composer(p)).correct


def test_a_mirrored_chain_is_a_repeat() -> None:
    p = sheet(scene=groups(1, 2, 3), relations=["<", ">"], chain=True, require={"min": 2})
    assert verdict(p, "1<3>2", "2<3>1").reason == "repeat"


@pytest.mark.parametrize(
    "fields",
    [
        {"instruction": "x", "facts": [[-30, 31, 1]]},
        {"choose": {"values": [-30, -29], "left": ["?"], "relation": "<", "right": [1]}},
        {"facts": [[5, 2, 7]]},
        {"scene": groups(2, 3), "slots": [{}], "require": {"add": 1, "sub": 1}},
    ],
)
def test_sheets_that_could_not_be_finished_are_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r".+"):
        sheet(**fields)


def test_rows_without_columns_are_drawn_in_their_rows() -> None:
    p = sheet(items=[{"kind": "star", "row": r} for r in (0, 0, 1)], group_by=["row"])
    nodes = composer_stimulus(p, random.Random(1))["panels"][0]["scene"]["nodes"]
    assert sorted(n["at"][1] for n in nodes) == [60, 60, 150]


def test_an_empty_sheet_of_signs_still_draws() -> None:
    p = sheet(scene=groups(0, 0), annotate="between")
    assert composer_stimulus(p, random.Random(1))["panels"][0]["scene"]


@pytest.mark.parametrize(("n", "words"), [(77, "seventyseven"), (101, "onehundredandone"), (1000, "onethousand")])
def test_large_numbers_are_spelled(n: int, words: str) -> None:
    assert _number_word(n) == (words, str(n))
