"""Rubric marker clauses added after the audit: drawings, ages, fewest and most, first letters, families, second tries."""

from __future__ import annotations

import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.rubric_marker import RubricMarkerGenerator, RubricMarkerParams
from strata_python.rubric import RubricParams, eval_rubric, example_rows, family_checkers, mark, stimulus
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording


def _params(**data: Any) -> RubricParams:
    return RubricParams.model_validate({"prompt": "Q", **data})


def _poly(points: list[tuple[float, float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for (ax, ay), (bx, by) in zip(points, [*points[1:], points[0]], strict=True):
        out += [[ax + (bx - ax) * i / 20, ay + (by - ay) * i / 20 + (i % 3)] for i in range(20)]
    return out


SQUARE = _poly([(100, 100), (300, 100), (300, 300), (100, 300)])
OBLONG = _poly([(100, 100), (500, 100), (500, 260), (100, 260)])
TRIANGLE = _poly([(200, 100), (320, 310), (80, 310)])
CIRCLE = [[200 + 100 * math.cos(a / 30), 200 + 100 * math.sin(a / 30)] for a in range(189)]


@pytest.mark.parametrize(
    ("shape", "line", "right"),
    [
        ("square", SQUARE, True),
        ("rectangle", SQUARE, True),
        ("rectangle", OBLONG, True),
        ("square", OBLONG, False),
        ("triangle", TRIANGLE, True),
        ("circle", CIRCLE, True),
        ("circle", SQUARE, False),
        ("triangle", CIRCLE, False),
        ("square", SQUARE[:30], False),
    ],
)
def test_drawn_shapes(shape: str, line: list[list[float]], right: bool) -> None:
    p = _params(mode="constraint", input="drawing", constraints=[{"shape": shape}])
    got = mark(p, {"input": "drawing", "strokes": [{"points": line}]})
    assert (got.status == "correct") is right


def test_mirror_and_bad_drawings() -> None:
    p = _params(mode="constraint", input="drawing", constraints=[{"mirror": "vertical"}])
    assert mark(p, {"strokes": [TRIANGLE]}).status == "correct"
    lopsided = _poly([(100, 100), (400, 300), (100, 300)])
    assert mark(p, {"strokes": [lopsided]}).status == "incorrect"
    assert mark(p, {"strokes": []}).reason == "blank"
    for bad in ({}, {"strokes": "x"}, {"strokes": [[[1]]]}, {"strokes": [[[float("nan"), 1]]]}):
        assert mark(p, bad).reason == "invalid_value"
    assert "constraints" not in stimulus(p)


def test_drawing_round_generates_and_verifies() -> None:
    gen = RubricMarkerGenerator()
    params = RubricMarkerParams(rubric=_params(mode="constraint", input="drawing", constraints=[{"shape": "square"}]))
    step = Step(label="s", scaffolding="independent")
    built = gen.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(1))  # noqa: S311
    assert gen.verify_round(built, built.key) == []
    assert gen.sample_responses(built, built.key).valid == ()


def test_drawing_constraints_need_drawing_input() -> None:
    with pytest.raises(ValidationError):
        _params(mode="constraint", input="slots", constraints=[{"shape": "square"}])


def test_age_difference_in_years_and_months() -> None:
    slots = [{"id": i, "max": 11 if i.endswith("m") else 100} for i in ("ay", "am", "by", "bm", "dy", "dm")]
    p = _params(
        mode="constraint",
        input="slots",
        private=True,
        slots=slots,
        constraints=[{"difference": {"a": ["ay", "am"], "b": ["by", "bm"], "is": ["dy", "dm"]}}],
    )
    right = {"ay": 8, "am": 2, "by": 5, "bm": 9, "dy": 2, "dm": 5}
    assert mark(p, {"rows": [right]}).status == "correct"
    wrong = mark(p, {"rows": [{**right, "dm": 6}], "attempt": 3})
    assert wrong.status == "incorrect"
    assert wrong.feedback == ""  # private: nothing about the answer comes back


def test_fewest_and_most_must_be_strict() -> None:
    slots = [{"id": i, "max": 13, "rows": 5} for i in ("five", "two", "one")]
    p = _params(
        mode="constraint",
        input="slots",
        slots=slots,
        constraints=[
            {
                "relation": [
                    "five",
                    "+",
                    "five",
                    "+",
                    "five",
                    "+",
                    "five",
                    "+",
                    "five",
                    "+",
                    "two",
                    "+",
                    "two",
                    "+",
                    "one",
                    "=",
                    13,
                ]
            },
            {"distinct": ["five", "two", "one"]},
            {"extremes": ["five", "two", "one"]},
        ],
    )
    rows = example_rows(p)
    assert rows is not None
    assert mark(p, {"rows": rows}).status == "correct"
    tied = [
        dict(zip(("five", "two", "one"), r, strict=True))
        for r in [(2, 1, 1), (2, 0, 3), (1, 4, 0), (1, 1, 6), (0, 5, 3)]
    ]
    assert "extremes3" in mark(p, {"rows": tied}).unmet


def test_word_starting_with_a_letter() -> None:
    p = _params(
        mode="constraint",
        input="slots",
        slots=[{"id": "w", "type": "word"}],
        constraints=[{"initial": ["w"], "is": "b"}],
    )
    assert mark(p, {"rows": [{"w": "boat"}]}).status == "unscored"
    known = {"boat", "cat"}.__contains__
    assert mark(p, {"rows": [{"w": "Boat"}]}, dictionary=known).status == "correct"
    assert mark(p, {"rows": [{"w": "cat"}]}, dictionary=known).status == "incorrect"
    assert mark(p, {"rows": [{"w": "bzzq"}]}, dictionary=known).status == "incorrect"


def test_families_for_pictures_and_parts_are_known() -> None:
    assert {"equation_from_picture", "part_whole", "inequality_set", "sequence_rule"} <= set(family_checkers())


def test_one_answer_after_the_second_try() -> None:
    p = _params(mode="accept", input="text", accept=[{"value": "green"}], hint="Look at the shorts.")
    assert "One answer" not in mark(p, {"text": "red", "attempt": 1}).feedback
    assert mark(p, {"text": "red", "attempt": 2}).feedback == "Look at the shorts. One answer is: green"


def test_picture_choices() -> None:
    p = _params(
        mode="accept",
        input="choice",
        choices=["apple", "ball"],
        choice_pictures={"apple": "apple"},
        accept=[{"value": "apple"}],
    )
    assert stimulus(p)["choice_pictures"] == {"apple": "apple"}
    with pytest.raises(ValidationError):
        _params(mode="open", input="choice", choices=["a", "b"], choice_pictures={"c": "apple"})


def test_eval_counts_agreement_and_never_model_failure() -> None:
    p = _params(
        mode="explain",
        rubric={
            "criteria": [{"id": "c", "text": "says five"}],
            "examples": {"pass": ["five", "five!", "it is five"], "fail": ["red", "no", "blue"]},
        },
    )

    def judge(prompt: str, schema: dict[str, Any]) -> object:
        del schema
        met = "five" in prompt.rsplit('"reply"', 1)[1]
        return {"criteria": [{"id": "c", "met": met, "quote": "five" if met else ""}]}

    assert eval_rubric(p, judge) == {"total": 6, "agreed": 6, "wrong": []}
    assert eval_rubric(p, lambda _p, _s: "nonsense")["agreed"] == 0
