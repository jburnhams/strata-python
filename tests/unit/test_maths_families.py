"""Unit tests for `strata_python.maths` exercise generators, `Verdict` checkers, and 6-layer verification."""

from __future__ import annotations

import math
import random

import pytest
from pydantic import ValidationError

from strata_python.maths import (
    MATHS_GENERATORS,
    BarModelGenerator,
    BarModelParams,
    ColumnAdditionGenerator,
    ColumnAdditionParams,
    ComparisonSignsGenerator,
    ComparisonSignsParams,
    FactFamilyGenerator,
    FactFamilyParams,
    FractionShadingGenerator,
    FractionShadingParams,
    MissingEquationGenerator,
    MissingEquationParams,
    NumberPyramidGenerator,
    NumberPyramidParams,
    NumberSequenceGenerator,
    NumberSequenceParams,
    OperationChainGenerator,
    OperationChainParams,
    build_pyramid,
    check_bar_model,
    check_column_addition,
    check_column_subtraction,
    check_comparison_signs,
    check_fact_family,
    check_fraction_shading,
    check_missing_equation,
    check_number_sequence,
    check_operation_chain,
    check_pyramid,
    compute_carries,
    expected_fact_family,
    expected_signs,
    register_maths_generators,
    run_chain,
    solve_pyramid,
    sum_without_carries,
)
from strata_python.maths._common import format_tenths, parse_int_list, parse_tenths, pick_text
from strata_python.templates import (
    CurriculumSpec,
    GeneratorRegistry,
    GeneratorSpec,
    IconRef,
    InputBinding,
    MechanicsSpec,
    RoundTemplate,
    SkillLink,
    Step,
    StimulusSpec,
    VerificationContext,
    Wording,
    verify_template,
)


def _ctx() -> VerificationContext:
    return VerificationContext(
        curriculum_skills=frozenset({"maths.number.add_sub.calculate", "maths.number.add_sub.properties_inverse"}),
        input_sources=frozenset({"procedural"}),
        etch_assets=None,
    )


def _template(
    tid: str,
    ref: str,
    steps: tuple[Step, ...],
    *,
    base_params: dict[str, object] | None = None,
    interaction: str = "encode_compose",
    wording: Wording | None = None,
) -> RoundTemplate:
    return RoundTemplate(
        schema_version=1,
        id=tid,
        role="practice",
        title=tid.replace("_", " ").title(),
        description=f"Test template for {ref}.",
        icon=IconRef(picture="abacus"),
        area="maths",
        curriculum=CurriculumSpec(
            skills=(
                SkillLink(skill="maths.number.add_sub.calculate", role="primary"),
                SkillLink(skill="maths.number.add_sub.properties_inverse", role="secondary"),
            )
        ),
        mechanics=MechanicsSpec(
            stimulus=StimulusSpec(stage=tid, prompt_modality="spoken_and_text"),
            interaction=interaction,
            scoring="verifier_check",
            option_renderer=None,
        ),
        inputs={"items": InputBinding(source="procedural")},
        generator=GeneratorSpec(ref=ref, version=1, params=base_params or {}, data={}),
        wording=wording or Wording(),
        steps=steps,
    )


def _registry() -> GeneratorRegistry:
    reg = GeneratorRegistry()
    register_maths_generators(reg)
    return reg


def test_registry_registers_all_maths_generators() -> None:
    reg = _registry()
    assert len(MATHS_GENERATORS) == 59
    assert [g.ref for g in reg.list()] == [
        "strata.maths.arrange_pieces",
        "strata.maths.arrow_diagram",
        "strata.maths.bar_model",
        "strata.maths.basket_additions",
        "strata.maths.branching_arrows",
        "strata.maths.calendar_days",
        "strata.maths.chance_lists",
        "strata.maths.classification",
        "strata.maths.coin_model",
        "strata.maths.column_addition",
        "strata.maths.combinations",
        "strata.maths.comparison_count",
        "strata.maths.comparison_signs",
        "strata.maths.diagram_entry",
        "strata.maths.draw_cut",
        "strata.maths.equation_from_picture",
        "strata.maths.fact_family",
        "strata.maths.factor_list",
        "strata.maths.fold_lines",
        "strata.maths.fraction_shading",
        "strata.maths.game_engine",
        "strata.maths.grid_work",
        "strata.maths.growing_pattern",
        "strata.maths.heard_count",
        "strata.maths.inequality_set",
        "strata.maths.manipulatives",
        "strata.maths.mark_correct",
        "strata.maths.measure_compare",
        "strata.maths.measurement_conversion",
        "strata.maths.mirror_fold",
        "strata.maths.missing_digit",
        "strata.maths.missing_equation",
        "strata.maths.number_crossword",
        "strata.maths.number_grid",
        "strata.maths.number_line_marking",
        "strata.maths.number_order",
        "strata.maths.number_pyramid",
        "strata.maths.number_sequence",
        "strata.maths.operation_chain",
        "strata.maths.own_sort",
        "strata.maths.part_whole",
        "strata.maths.path_count",
        "strata.maths.pattern_continue",
        "strata.maths.pen_canvas",
        "strata.maths.place_value",
        "strata.maths.position_ordinal",
        "strata.maths.prime_list",
        "strata.maths.product_puzzles",
        "strata.maths.roman_numerals",
        "strata.maths.round_route",
        "strata.maths.rubric_marker",
        "strata.maths.rule_rewrite",
        "strata.maths.ruler",
        "strata.maths.sequence_rule",
        "strata.maths.shape_attributes",
        "strata.maths.shape_properties",
        "strata.maths.spoken_answer",
        "strata.maths.value_entry",
        "strata.maths.word_problem_story",
    ]
    for cap in reg.capabilities():
        assert cap["allowed_scoring"] == ["verifier_check"]


def test_common_helpers_edge_cases() -> None:
    assert parse_int_list("123") is None
    assert parse_int_list([1, True]) is None
    assert parse_int_list([1, 2]) == [1, 2]
    assert format_tenths(15) == "1.5"
    assert format_tenths(-3) == "-0.3"
    assert parse_tenths(2) == 20
    assert parse_tenths(True) is None
    assert parse_tenths("") is None
    assert parse_tenths("abc") is None
    assert parse_tenths("NaN") is None
    assert parse_tenths("1.25") is None
    assert parse_tenths("1E+999999999") is None
    assert parse_tenths(" 1.5 ") == 15
    assert pick_text({"other": "hi"}, "default") == "hi"
    assert pick_text({"default": "ok", "other": "no"}, "default") == "ok"


@pytest.mark.parametrize(
    "tpl",
    [
        _template(
            "number_pyramid",
            "strata.maths.number_pyramid",
            (
                Step(label="3-row upper", scaffolding="supported", params={"height": 3, "hide_mode": "upper_only"}),
                Step(label="3-row child", scaffolding="independent", params={"height": 3, "hide_mode": "one_child"}),
                Step(label="4-row mixed", scaffolding="stretch", params={"height": 4, "hide_mode": "mixed"}),
            ),
            base_params={"min_base": 0, "max_base": 10},
        ),
        _template(
            "bar_model",
            "strata.maths.bar_model",
            (
                Step(label="missing part", scaffolding="supported", params={"hide_mode": "part", "max_whole": 10}),
                Step(label="missing whole", scaffolding="independent", params={"hide_mode": "whole", "max_whole": 20}),
                Step(
                    label="3-part mixed",
                    scaffolding="stretch",
                    params={"hide_mode": "mixed", "parts_count": 3, "min_whole": 3, "max_whole": 20},
                ),
            ),
            base_params={"min_whole": 2, "allow_zero": False},
        ),
        _template(
            "fact_family",
            "strata.maths.fact_family",
            (
                Step(label="to 5", scaffolding="supported", params={"max_part": 5, "allow_doubles": True}),
                Step(
                    label="to 12 no doubles", scaffolding="independent", params={"max_part": 12, "allow_doubles": False}
                ),
            ),
        ),
        _template(
            "column_addition",
            "strata.maths.column_addition",
            (
                Step(
                    label="no carry digits only",
                    scaffolding="supported",
                    params={"require_carry": "never", "check_carries": False, "min_term": 10, "max_term": 44},
                ),
                Step(
                    label="carry checked",
                    scaffolding="independent",
                    params={"require_carry": "always", "check_carries": True, "min_term": 15, "max_term": 99},
                ),
                Step(
                    label="3 terms any",
                    scaffolding="stretch",
                    params={"num_terms": 3, "require_carry": "any", "min_term": 10, "max_term": 99},
                ),
            ),
        ),
        _template(
            "missing_equation",
            "strata.maths.missing_equation",
            (
                Step(
                    label="add/sub result",
                    scaffolding="supported",
                    params={"operations": ["+", "-"], "missing_slot": "result"},
                ),
                Step(
                    label="add/sub mixed",
                    scaffolding="independent",
                    params={"operations": ["+", "-"], "missing_slot": "mixed"},
                ),
                Step(
                    label="all four ops",
                    scaffolding="stretch",
                    params={"operations": ["+", "-", "*", "/"], "missing_slot": "mixed", "max_value": 12},
                ),
            ),
        ),
        _template(
            "comparison_signs",
            "strata.maths.comparison_signs",
            (
                Step(label="pairs no ties", scaffolding="supported", params={"count": 2, "allow_equal": False}),
                Step(label="pairs with ties", scaffolding="independent", params={"count": 2, "allow_equal": True}),
                Step(
                    label="signed chain",
                    scaffolding="stretch",
                    params={"count": 4, "min_value": -10, "max_value": 10, "allow_negative": True},
                ),
            ),
        ),
        _template(
            "number_sequence",
            "strata.maths.number_sequence",
            (
                Step(label="end whole", scaffolding="supported", params={"steps": [1, 2, 5], "hidden_mode": "end"}),
                Step(
                    label="middle neg",
                    scaffolding="independent",
                    params={"steps": [-2, -5], "hidden_mode": "middle", "hidden_count": 2},
                ),
                Step(
                    label="tenths mixed",
                    scaffolding="stretch",
                    params={"steps": [1, 2, -5], "use_tenths": True, "hidden_mode": "mixed", "hidden_count": 2},
                ),
            ),
        ),
        _template(
            "operation_chain",
            "strata.maths.operation_chain",
            (
                Step(
                    label="end add/sub", scaffolding="supported", params={"operations": ["+", "-"], "hide_mode": "end"}
                ),
                Step(
                    label="intermediates",
                    scaffolding="independent",
                    params={"operations": ["+", "-", "*"], "hide_mode": "intermediates"},
                ),
                Step(
                    label="reverse start",
                    scaffolding="stretch",
                    params={"operations": ["+", "-", "*", "/"], "hide_mode": "start", "chain_length": 3},
                ),
            ),
        ),
        _template(
            "fraction_shading",
            "strata.maths.fraction_shading",
            (
                Step(
                    label="match cells",
                    scaffolding="supported",
                    params={"denominators": [2, 4], "subdivide_max": 1, "arrangements": 1},
                ),
                Step(
                    label="subdivided",
                    scaffolding="independent",
                    params={"denominators": [2, 3, 4], "subdivide_max": 3, "arrangements": 1},
                ),
                Step(
                    label="multiple ways",
                    scaffolding="stretch",
                    params={"denominators": [2, 3, 4], "subdivide_max": 2, "arrangements": 3},
                ),
            ),
        ),
        _template(
            "value_entry",
            "strata.maths.value_entry",
            (
                Step(label="supported", scaffolding="supported", params={"kind": "number"}),
                Step(label="independent", scaffolding="independent", params={}),
            ),
        ),
        _template(
            "diagram_entry",
            "strata.maths.diagram_entry",
            (
                Step(label="supported", scaffolding="supported", params={"layout": "table"}),
                Step(label="independent", scaffolding="independent", params={}),
            ),
        ),
        _template(
            "ruler",
            "strata.maths.ruler",
            (
                Step(label="supported", scaffolding="supported", params={"task": "draw"}),
                Step(label="independent", scaffolding="independent", params={"task": "estimate_measure"}),
            ),
        ),
        _template(
            "draw_cut",
            "strata.maths.draw_cut",
            (
                Step(label="supported", scaffolding="supported", params={"task": "shape"}),
                Step(label="independent", scaffolding="independent", params={"task": "cut"}),
            ),
        ),
        _template(
            "arrange_pieces",
            "strata.maths.arrange_pieces",
            (
                Step(label="supported", scaffolding="supported", params={"task": "tile"}),
                Step(label="independent", scaffolding="independent", params={"task": "join"}),
            ),
        ),
    ],
)
def test_all_generators_pass_verify_template_draft_and_publish_modes(tpl: RoundTemplate) -> None:
    report = verify_template(tpl, _registry(), _ctx(), mode="draft", seeds=200)
    assert report.ok, f"{tpl.id} failed: {report.issues}"
    errors = [i for i in report.issues if i.severity == "error"]
    assert errors == []
    # Also ensure publish-mode sweep passes cleanly on 1000 seeds without warnings or errors.
    pub = verify_template(tpl, _registry(), _ctx(), mode="publish", seeds=1000)
    assert pub.ok, f"{tpl.id} publish failed: {pub.issues}"


def test_number_pyramid_solver_checker_and_validation() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        build_pyramid([5])
    with pytest.raises(ValidationError):
        NumberPyramidParams(min_base=10, max_base=2)
    with pytest.raises(ValidationError):
        NumberPyramidParams(min_base=-1, max_base=5, allow_negative=False)

    full = build_pyramid([2, 3, 4])
    assert full == [[12], [5, 7], [2, 3, 4]]
    assert solve_pyramid([[None]]) is None
    assert solve_pyramid([[12], [5]]) is None
    assert solve_pyramid([[99], [5, 7], [2, 3, 4]]) is None
    assert solve_pyramid([[None], [None, None], [2, None, None]]) is None
    assert solve_pyramid([[12], [None, 7], [2, None, 4]]) == full

    puzzle = [[None], [5, None], [2, 3, 4]]
    hidden = [(0, 0), (1, 1)]
    assert check_pyramid(puzzle, hidden, [12, 7]).correct is True
    assert check_pyramid(puzzle, hidden, [12]).reason == "wrong_length"
    assert check_pyramid(puzzle, hidden, "bad").reason == "invalid_value"
    assert check_pyramid(puzzle, hidden, [-1, 7]).reason == "invalid_value"
    assert check_pyramid(puzzle, hidden, [11, 7]).reason == "sum_mismatch"
    assert check_pyramid(puzzle, hidden, [12, 7], submitted_grid="bad").reason == "invalid_value"
    assert check_pyramid(puzzle, hidden, [12, 7], submitted_grid=[[12]]).reason == "wrong_length"
    assert check_pyramid(puzzle, hidden, [12, 7], submitted_grid=[["x"], [5, 7], [2, 3, 4]]).reason == "invalid_value"
    assert check_pyramid(puzzle, hidden, [12, 7], submitted_grid=[[12], [5, 7], [2, 3]]).reason == "wrong_length"
    assert check_pyramid(puzzle, hidden, [12, 7], submitted_grid=[[12], [6, 7], [2, 3, 4]]).reason == "given_changed"
    assert check_pyramid([[12], [5, 7], [2, 3, 4]], [(0, 0)], [12]).reason == "given_changed"

    gen = NumberPyramidGenerator()
    built = gen.generate(
        _ctx(),
        NumberPyramidParams(height=3, hide_mode="upper_only"),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(1),  # noqa: S311,
    )
    assert (
        gen.verify_round(
            built, {"puzzle": [[None], [None, None], [2, None, None]], "hidden": [(0, 0)], "solution": [1]}
        )
        != []
    )
    assert gen.verify_round(built, {"puzzle": built.key["puzzle"], "hidden": [], "solution": []}) != []
    assert (
        gen.verify_round(
            built, {"puzzle": built.key["puzzle"], "hidden": built.key["hidden"], "solution": [999, 999, 999]}
        )
        != []
    )
    leaked = type(built)(prompt=built.prompt, stimulus={**built.stimulus, "solution": [1]}, key=built.key)
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_bar_model_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        BarModelParams(min_whole=10, max_whole=5)
    with pytest.raises(ValidationError):
        BarModelParams(min_whole=2, max_whole=5, parts_count=3, allow_zero=False)
    assert check_bar_model(10, [7, None], 3).correct is True
    assert check_bar_model(10, [7, None], True).reason == "invalid_value"
    assert check_bar_model(10, [7, None], -1).reason == "invalid_value"
    assert check_bar_model(10, [7, None], 17).reason == "whole_as_part"
    assert check_bar_model(10, [7, None], 4).reason == "off_by_one"
    assert check_bar_model(10, [7, None], 9).reason is None
    assert check_bar_model(None, [7, 3], 10).correct is True
    assert check_bar_model(None, [7, 3], 4).reason == "wrong_operation"
    assert check_bar_model(None, [7, 3], 9).reason == "off_by_one"
    assert check_bar_model(None, [7, 3], 20).reason is None

    gen = BarModelGenerator()
    r = gen.generate(
        _ctx(),
        BarModelParams(allow_zero=True, hide_mode="whole"),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(2),  # noqa: S311,
    )
    assert r.stimulus["whole"] is None
    assert (
        gen.verify_round(
            type(r)(prompt=r.prompt, stimulus={"answer": 1}, key={"whole": None, "parts": [None, 2]}),
            {"whole": None, "parts": [None, 2]},
        )
        != []
    )


def test_fact_family_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        FactFamilyParams(min_part=5, max_part=2)
    with pytest.raises(ValidationError):
        FactFamilyParams(min_part=3, max_part=3, allow_doubles=False)
    assert len(expected_fact_family(4, 4)) == 2
    eqs = [
        {"left": left, "op": op, "right": r, "result": res} for left, op, r, res in sorted(expected_fact_family(3, 5))
    ]
    assert check_fact_family(3, 5, eqs).correct is True
    assert check_fact_family(3, 5, "bad").reason == "invalid_value"
    assert check_fact_family(3, 5, [123]).reason == "invalid_value"
    assert check_fact_family(3, 5, [{"left": 3, "op": "*", "right": 5, "result": 15}]).reason == "invalid_value"
    assert check_fact_family(3, 5, [eqs[0], eqs[0]]).reason == "duplicate_equation"
    assert check_fact_family(3, 5, [{"left": 9, "op": "+", "right": 3, "result": 12}]).reason == "wrong_numbers"
    assert check_fact_family(3, 5, [{"left": 3, "op": "-", "right": 8, "result": 5}]).reason == "false_equation"
    assert check_fact_family(3, 5, eqs[:2]).reason == "incomplete"
    extra_eqs = [
        {"left": left, "op": op, "right": r, "result": res} for left, op, r, res in sorted(expected_fact_family(4, 2))
    ]
    extra_eqs.append({"left": 4, "op": "-", "right": 2, "result": 2})
    extra_verdict = check_fact_family(4, 2, extra_eqs)
    assert extra_verdict.correct is False
    assert extra_verdict.reason == "extra_equation"
    assert extra_verdict.score < 1.0
    gen = FactFamilyGenerator()
    r = gen.generate(
        _ctx(),
        FactFamilyParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(3),  # noqa: S311,
    )
    assert (
        len(
            gen.verify_round(
                type(r)(prompt=r.prompt, stimulus={"equations": []}, key={"a": 2, "b": 3, "whole": 9}),
                {"a": 2, "b": 3, "whole": 9},
            )
        )
        == 2
    )


def test_column_addition_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        ColumnAdditionParams(min_term=20, max_term=10)
    with pytest.raises(ValidationError):
        ColumnAdditionParams(min_term=0, max_term=4, num_terms=2, require_carry="always")
    assert compute_carries([47, 25], 2) == [1, 0]
    assert sum_without_carries([47, 25], 2) == [6, 2]
    assert check_column_addition([47, 25], [7, 2], carries=[1, 0]).correct is True
    assert check_column_addition([47, 25], "bad").reason == "invalid_value"
    assert check_column_addition([47, 25], [7]).reason == "wrong_length"
    assert check_column_addition([47, 25], [10, 2]).reason == "invalid_value"
    assert check_column_addition([47, 25], [7, 2], carries=None, check_carries=True).reason == "invalid_value"
    assert check_column_addition([47, 25], [7, 2], carries="bad").reason == "invalid_value"
    assert check_column_addition([47, 25], [7, 2], carries=[1]).reason == "wrong_length"
    assert check_column_addition([47, 25], [7, 2], carries=[-1, 0]).reason == "invalid_value"
    assert check_column_addition([47, 25], [6, 2], carries=[0, 0]).reason == "missed_carry"
    assert check_column_addition([47, 25], [7, 1], carries=[1, 0]).reason == "off_by_one"
    assert check_column_addition([47, 25], [7, 2], carries=[0, 0]).reason == "wrong_carry"
    assert check_column_addition([47, 25], [5, 0], carries=[1, 0]).reason is None
    gen = ColumnAdditionGenerator()
    r = gen.generate(
        _ctx(),
        ColumnAdditionParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(4),  # noqa: S311,
    )
    assert (
        len(gen.verify_round(type(r)(prompt=r.prompt, stimulus={"digits": []}, key={"terms": [1]}), {"terms": [1]}))
        == 2
    )


def test_missing_equation_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        MissingEquationParams(operations=())
    with pytest.raises(ValidationError):
        MissingEquationParams(min_value=10, max_value=5)
    with pytest.raises(ValidationError):
        MissingEquationParams(min_value=0, max_value=5, allow_zero=False)
    assert check_missing_equation(3, "+", 4, 7, "result", 7).correct is True
    assert check_missing_equation(3, "+", 4, 7, "result", 7.5).reason == "not_integer"
    assert check_missing_equation(3, "+", 4, 7, "result", "7").reason == "invalid_value"
    assert check_missing_equation(12, "/", 3, 4, "right", 0).reason == "invalid_value"
    assert check_missing_equation(3, "+", 4, 7, "result", 8).reason == "off_by_one"
    assert check_missing_equation(10, "-", 4, 6, "result", 14).reason == "wrong_operation"
    assert check_missing_equation(3, "+", 4, 7, "result", 20).reason is None
    gen = MissingEquationGenerator()
    r = gen.generate(
        _ctx(),
        MissingEquationParams(operations=("/",)),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(5),  # noqa: S311,
    )
    assert (
        len(
            gen.verify_round(
                type(r)(prompt=r.prompt, stimulus={"answer": 1}, key={"left": 4, "op": "/", "right": 0, "result": 1}),
                {"left": 4, "op": "/", "right": 0, "result": 1},
            )
        )
        == 3
    )


def test_comparison_signs_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        ComparisonSignsParams(min_value=10, max_value=5)
    with pytest.raises(ValidationError):
        ComparisonSignsParams(min_value=-1, max_value=5, allow_negative=False)
    with pytest.raises(ValidationError):
        ComparisonSignsParams(min_value=3, max_value=3, allow_equal=False)
    assert expected_signs([2, 5, 5, 1]) == ["<", "=", ">"]
    assert check_comparison_signs([2, 5, 5, 1], ["<", "=", ">"]).correct is True
    assert check_comparison_signs([2, 5], "bad").reason == "invalid_value"
    assert check_comparison_signs([2, 5], []).reason == "wrong_length"
    assert check_comparison_signs([2, 5], ["?"]).reason == "invalid_value"
    assert check_comparison_signs([5, 5], ["<"]).reason == "missed_equality"
    assert check_comparison_signs([2, 5], [">"]).reason == "reversed_sign"
    assert check_comparison_signs([2, 5], ["="]).reason is None
    gen = ComparisonSignsGenerator()
    assert (
        gen.expected_cardinality(
            ComparisonSignsParams(count=2, allow_equal=True), gen.DataModel(), Step(label="s", scaffolding="supported")
        )
        == 3
    )
    assert (
        gen.expected_cardinality(
            ComparisonSignsParams(count=2, allow_equal=False), gen.DataModel(), Step(label="s", scaffolding="supported")
        )
        == 2
    )
    assert (
        gen.expected_cardinality(
            ComparisonSignsParams(count=3), gen.DataModel(), Step(label="s", scaffolding="supported")
        )
        is None
    )
    r = gen.generate(
        _ctx(),
        ComparisonSignsParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(6),  # noqa: S311,
    )
    assert (
        len(
            gen.verify_round(
                type(r)(prompt=r.prompt, stimulus={"signs": []}, key={"values": [1, 2], "signs": []}),
                {"values": [1, 2], "signs": []},
            )
        )
        == 2
    )


def test_number_sequence_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        NumberSequenceParams(min_start=10, max_start=5)
    with pytest.raises(ValidationError):
        NumberSequenceParams(steps=(0,))
    with pytest.raises(ValidationError):
        NumberSequenceParams(length=4, hidden_count=3)
    assert check_number_sequence([10, 12], 2, [10, 12]).correct is True
    assert check_number_sequence([10], 2, "bad").reason == "invalid_value"
    assert check_number_sequence([10], 2, [10, 12]).reason == "wrong_length"
    assert check_number_sequence([10], 2, [6]).reason == "wrong_direction"
    assert check_number_sequence([10], 2, [12]).reason == "off_by_step"
    assert check_number_sequence([10], 3, [11]).reason == "off_by_one"
    assert check_number_sequence([10], 3, [99]).reason is None
    assert check_number_sequence([15], 2, ["1.5"], use_tenths=True).correct is True
    assert check_number_sequence([15], 2, ["bad"], use_tenths=True).reason == "invalid_value"
    assert check_number_sequence([15], 2, "1.5", use_tenths=True).reason == "invalid_value"
    gen = NumberSequenceGenerator()
    r = gen.generate(
        _ctx(),
        NumberSequenceParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(7),  # noqa: S311,
    )
    assert (
        len(
            gen.verify_round(
                type(r)(prompt=r.prompt, stimulus={"terms": [1, None, None], "expected": [2]}, key=r.key), r.key
            )
        )
        == 2
    )


def test_operation_chain_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        OperationChainParams(operations=())
    with pytest.raises(ValidationError):
        OperationChainParams(min_start=10, max_start=5)
    with pytest.raises(ValidationError):
        OperationChainParams(operations=("-",), min_start=2, max_start=2, chain_length=2)
    with pytest.raises(ValidationError):
        OperationChainParams(operations=("/",), min_start=1, max_start=3, chain_length=2)
    with pytest.raises(ValidationError):
        OperationChainParams(operations=("/",), min_start=5, max_start=5, chain_length=2)
    # Sparse division-only range where only a few starts support length 2.
    div_gen = OperationChainGenerator()
    for seed in range(20):
        div_round = div_gen.generate(
            _ctx(),
            OperationChainParams(operations=("/",), min_start=5, max_start=16, chain_length=2),
            div_gen.DataModel(),
            Wording(),
            Step(label="s", scaffolding="supported"),
            random.Random(seed),  # noqa: S311
        )
        assert all(pair[0] == "/" for pair in div_round.key["operations"])
    # Exercise subtraction-only reachability branch.
    sub_round = div_gen.generate(
        _ctx(),
        OperationChainParams(operations=("-",), min_start=3, max_start=5, chain_length=2),
        div_gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(0),  # noqa: S311
    )
    assert all(pair[0] == "-" for pair in sub_round.key["operations"])
    assert run_chain(4, [("+", 3), ("*", 2), ("/", 2), ("-", 1)]) == [4, 7, 14, 7, 6]
    assert check_operation_chain([7, 14], [("+", 3), ("*", 2)], None, [1, 2], [7, 14]).correct is True
    assert check_operation_chain([7], [("+", 3)], None, [1], "bad").reason == "invalid_value"
    assert check_operation_chain([7, 14], [("+", 3), ("*", 2)], None, [1, 2], [7]).reason == "wrong_length"
    assert (
        check_operation_chain([5], [("+", 3), ("*", 2)], 16, [0], [run_chain(16, [("+", 3), ("*", 2)])[-1]]).reason
        == "order_error"
    )
    assert check_operation_chain([7], [("+", 3)], None, [1], [8]).reason == "off_by_one"
    assert check_operation_chain([7], [("+", 3)], None, [1], [50]).reason is None
    gen = OperationChainGenerator()
    r = gen.generate(
        _ctx(),
        OperationChainParams(hide_mode="start", operations=("+", "-", "*", "/")),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(8),  # noqa: S311,
    )
    assert (
        len(
            gen.verify_round(
                type(r)(
                    prompt=r.prompt,
                    stimulus={"expected": []},
                    key={"operations": [["+", 1]], "hidden_indices": [0], "expected": [999], "final_value": 5},
                ),
                {"operations": [["+", 1]], "hidden_indices": [0], "expected": [999], "final_value": 5},
            )
        )
        == 2
    )


def test_fraction_shading_checker_and_validation() -> None:
    with pytest.raises(ValidationError):
        FractionShadingParams(denominators=(1,))
    assert check_fraction_shading(4, 1, 2, 1, [[0, 2]]).correct is True
    assert check_fraction_shading(4, 1, 2, 2, [[0, 1], [2, 3]]).correct is True
    assert check_fraction_shading(4, 1, 2, 1, "bad").reason == "invalid_value"
    assert check_fraction_shading(4, 1, 2, 2, [[0, 1]]).reason == "wrong_count"
    assert check_fraction_shading(4, 1, 2, 1, ["bad"]).reason == "invalid_value"
    assert check_fraction_shading(4, 1, 2, 1, [[0, 4]]).reason == "out_of_range"
    assert check_fraction_shading(4, 1, 2, 1, [[0, 0]]).reason == "duplicate_cell"
    assert check_fraction_shading(4, 1, 2, 2, [[0, 1], [1, 0]]).reason == "duplicate_arrangement"
    assert check_fraction_shading(4, 1, 2, 1, [[0]]).reason == "wrong_proportion"
    assert check_fraction_shading(4, 1, 2, 1, [[0, 1, 2]]).reason == "wrong_count"
    gen = FractionShadingGenerator()
    assert (
        gen.check({"cells": 4, "numerator": 1, "denominator": 2, "arrangements": 1}, {"cells": [1, 3]}).correct is True
    )
    r = gen.generate(
        _ctx(),
        FractionShadingParams(denominators=(4,), arrangements=3),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        random.Random(9),  # noqa: S311,
    )
    assert math.comb(int(r.key["cells"]), int(r.key["target_cells"])) >= 3
    assert (
        len(
            gen.verify_round(
                type(r)(
                    prompt=r.prompt,
                    stimulus={"target_cells": 1},
                    key={"cells": 5, "denominator": 4, "target_cells": 1, "arrangements": 6},
                ),
                {"cells": 5, "denominator": 4, "target_cells": 1, "arrangements": 6},
            )
        )
        == 3
    )


def test_column_subtraction_rounds_and_marking() -> None:
    generator = ColumnAdditionGenerator()
    for seed in range(100):
        need = "always" if seed % 2 else "never"
        params = ColumnAdditionParams(operation="subtract", min_term=10, max_term=999, require_carry=need)
        rng = random.Random(seed)  # noqa: S311
        built = generator.generate(
            _ctx(), params, generator.DataModel(), Wording(), Step(label="columns", scaffolding="independent"), rng
        )
        top, bottom = built.stimulus["terms"]
        assert built.stimulus["op"] == "-"
        assert top >= bottom
        assert any(top % 10**n < bottom % 10**n for n in (1, 2, 3)) == (need == "always")
        samples = generator.sample_responses(built, built.key)
        assert all(generator.check(built.key, r).correct for r in samples.valid)
        assert not any(generator.check(built.key, r).correct for r in samples.invalid)
        assert all(generator.check(built.key, t.response).reason == t.misconception for t in samples.traps)
        assert not generator.verify_round(built, built.key)

    assert check_column_subtraction([52, 27], [2, 5]).correct
    assert check_column_subtraction([52, 47], [None, 5]).correct
    assert check_column_subtraction([52, 27], [3, 5]).reason == "smaller_from_larger"
    assert check_column_subtraction([52, 27], [None, 5]).reason == "invalid_value"
    assert check_column_subtraction([52, 27], [5]).reason == "wrong_length"
    mixed = ColumnAdditionParams(operation="mixed")
    drawn_ops: set[str] = set()
    for seed in range(40):
        rng = random.Random(seed)  # noqa: S311
        step = Step(label="columns", scaffolding="independent")
        built = generator.generate(_ctx(), mixed, generator.DataModel(), Wording(), step, rng)
        drawn_ops.add(built.stimulus.get("op", "+"))
        samples = generator.sample_responses(built, built.key)
        assert all(generator.check(built.key, r).correct for r in samples.valid)
    assert drawn_ops == {"+", "-"}

    with pytest.raises(ValueError, match="more than one ten"):
        ColumnAdditionParams(operation="subtract", min_term=10, max_term=19, require_carry="always")
    with pytest.raises(ValueError, match="num_terms 2"):
        ColumnAdditionParams(operation="mixed", num_terms=3)
