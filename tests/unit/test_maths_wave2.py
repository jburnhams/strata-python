"""Unit tests for Wave 2 `strata_python.maths` generators, pure checkers, and 6-layer verification."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest
from pydantic import ValidationError

from strata_python.maths import (
    MATHS_GENERATORS,
    BranchingArrowsGenerator,
    BranchingArrowsParams,
    ClassificationGenerator,
    ClassificationParams,
    FactorListGenerator,
    FactorListParams,
    FoldLinesGenerator,
    FoldLinesParams,
    MeasurementConversionGenerator,
    MeasurementConversionParams,
    MissingDigitGenerator,
    MissingDigitParams,
    NumberGridGenerator,
    NumberGridParams,
    NumberOrderGenerator,
    NumberOrderParams,
    PlaceValueGenerator,
    PlaceValueParams,
    PrimeListGenerator,
    PrimeListParams,
    RomanNumeralsGenerator,
    RomanNumeralsParams,
    ShapePropertiesGenerator,
    ShapePropertiesParams,
    all_generators,
    apply_branch_op,
    build_number_grid,
    check_branching_arrows,
    check_classification,
    check_factor_list,
    check_fold_lines,
    check_measurement_conversion,
    check_missing_digit,
    check_number_grid,
    check_number_order,
    check_place_value,
    check_prime_list,
    check_roman_numerals,
    check_shape_property,
    convert_amount,
    describe_predicate,
    eval_predicate,
    expanded_form,
    expected_fold_angles,
    format_decimal,
    grid_property_count,
    int_to_roman,
    is_prime,
    positive_factors,
    primes_in_range,
    register_maths_generators,
    roman_to_int,
    solid_property_count,
    solve_missing_digit,
    validate_grid_rows,
    value_to_digits,
)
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


def _rng(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311


def _ctx() -> VerificationContext:
    return VerificationContext(
        curriculum_skills=frozenset({"maths.number.add_sub.calculate", "maths.geometry.shapes.properties_3d"}),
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
        curriculum=CurriculumSpec(skills=(SkillLink(skill="maths.number.add_sub.calculate", role="primary"),)),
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


def test_all_generators_helper_matches_constant() -> None:
    assert all_generators() is MATHS_GENERATORS
    assert len(all_generators()) == 59


WAVE2_TEMPLATES: tuple[RoundTemplate, ...] = (
    _template(
        "number_grid",
        "strata.maths.number_grid",
        (
            Step(
                label="scattered positive",
                scaffolding="supported",
                params={"rows": 3, "columns": 5, "steps": [1, 2, 5], "hide_mode": "scattered"},
            ),
            Step(
                label="row and column",
                scaffolding="independent",
                params={
                    "rows": 2,
                    "columns": 4,
                    "steps": [2, 10],
                    "hide_mode": "row",
                    "min_hidden": 2,
                    "max_hidden": 5,
                },
            ),
            Step(
                label="column negative allowed",
                scaffolding="stretch",
                params={
                    "rows": 2,
                    "columns": 3,
                    "steps": [-2, -5],
                    "min_start": -20,
                    "max_start": 40,
                    "hide_mode": "column",
                    "allow_negative": True,
                },
            ),
            Step(
                label="adjacent countdown non-negative",
                scaffolding="stretch",
                params={
                    "rows": 2,
                    "columns": 4,
                    "steps": [-2],
                    "min_start": 10,
                    "max_start": 40,
                    "hide_mode": "adjacent",
                    "min_hidden": 2,
                    "max_hidden": 3,
                },
            ),
        ),
    ),
    _template(
        "place_value",
        "strata.maths.place_value",
        (
            Step(
                label="numeral blank leading zero",
                scaffolding="supported",
                params={"width": 3, "row_count": 2, "blank_leading_zero": True, "display_mode": "numeral"},
            ),
            Step(
                label="expanded strict leading zero",
                scaffolding="independent",
                params={"width": 3, "row_count": 2, "blank_leading_zero": False, "display_mode": "expanded"},
            ),
            Step(
                label="internal zero mixed",
                scaffolding="stretch",
                params={
                    "width": 4,
                    "row_count": 2,
                    "require_internal_zero": True,
                    "display_mode": "mixed",
                    "max_value": 5000,
                },
            ),
        ),
    ),
    _template(
        "number_order",
        "strata.maths.number_order",
        (
            Step(
                label="ascending with ties",
                scaffolding="supported",
                params={"count": 5, "min_value": 0, "max_value": 15, "direction": "ascending", "allow_ties": True},
            ),
            Step(
                label="descending distinct",
                scaffolding="independent",
                params={"count": 4, "min_value": 0, "max_value": 100, "direction": "descending", "allow_ties": False},
            ),
            Step(
                label="mixed signed",
                scaffolding="stretch",
                params={
                    "count": 5,
                    "min_value": -20,
                    "max_value": 20,
                    "direction": "mixed",
                    "allow_negative": True,
                },
            ),
        ),
        interaction="place_sequence",
    ),
    _template(
        "classification",
        "strata.maths.classification",
        (
            # Two answers each: a small sort has few, and is still a round that can be published.
            Step(
                label="one number",
                scaffolding="supported",
                params={
                    "count": 1,
                    "min_value": 1,
                    "max_value": 2,
                    "predicates": ["even"],
                    "require_both_nonempty": False,
                },
            ),
            Step(
                label="one for each box",
                scaffolding="supported",
                params={"count": 2, "min_value": 1, "max_value": 5, "predicates": ["even"]},
            ),
            Step(
                label="parity",
                scaffolding="supported",
                params={"count": 6, "min_value": 1, "max_value": 30, "predicates": ["even", "odd"]},
            ),
            Step(
                label="digits and bounds",
                scaffolding="independent",
                params={
                    "count": 8,
                    "min_value": 0,
                    "max_value": 99,
                    "predicates": ["two_digit", "contains_digit", "lt", "le", "gt", "ge", "multiple_of"],
                },
            ),
            Step(
                label="optional empty group",
                scaffolding="stretch",
                params={
                    "count": 6,
                    "min_value": 1,
                    "max_value": 40,
                    "predicates": ["multiple_of"],
                    "require_both_nonempty": False,
                },
            ),
        ),
        interaction="place_sort",
    ),
    _template(
        "branching_arrows",
        "strata.maths.branching_arrows",
        (
            Step(
                label="add sub all",
                scaffolding="supported",
                params={"operations": ["+", "-"], "hide_mode": "all", "min_branches": 2, "max_branches": 3},
            ),
            Step(
                label="all ops some",
                scaffolding="independent",
                params={"operations": ["+", "-", "*", "/"], "hide_mode": "some"},
            ),
            Step(
                label="mul div one",
                scaffolding="stretch",
                params={"operations": ["*", "/"], "hide_mode": "one", "min_start": 6, "max_start": 60},
            ),
        ),
    ),
    _template(
        "missing_digit",
        "strata.maths.missing_digit",
        (
            Step(
                label="no carry first addend",
                scaffolding="supported",
                params={
                    "width": 2,
                    "min_hidden": 1,
                    "max_hidden": 2,
                    "hide_rows": "first_addend",
                    "require_carry": "never",
                },
            ),
            Step(
                label="carry addends",
                scaffolding="independent",
                params={
                    "width": 3,
                    "min_hidden": 1,
                    "max_hidden": 3,
                    "hide_rows": "addends",
                    "require_carry": "always",
                },
            ),
            Step(
                label="all digits challenge",
                scaffolding="stretch",
                params={"width": 4, "use_all_digits": True},
            ),
        ),
    ),
    _template(
        "measurement_conversion",
        "strata.maths.measurement_conversion",
        (
            Step(
                label="integer to smaller",
                scaffolding="supported",
                params={
                    "dimensions": ["length", "mass", "capacity", "money"],
                    "direction": "to_smaller",
                    "require_integer_result": True,
                },
            ),
            Step(
                label="integer to larger",
                scaffolding="independent",
                params={
                    "dimensions": ["length", "money"],
                    "direction": "to_larger",
                    "min_value": 100,
                    "max_value": 5000,
                    "require_integer_result": True,
                },
            ),
            Step(
                label="decimal both",
                scaffolding="stretch",
                params={"direction": "both", "min_count": 2, "max_count": 4},
            ),
        ),
    ),
    _template(
        "roman_numerals",
        "strata.maths.roman_numerals",
        (
            Step(
                label="to roman 1 to 12",
                scaffolding="supported",
                params={"min_value": 1, "max_value": 12, "direction": "to_roman", "min_count": 1, "max_count": 2},
            ),
            Step(
                label="from roman subtractive",
                scaffolding="independent",
                params={
                    "min_value": 4,
                    "max_value": 100,
                    "direction": "from_roman",
                    "require_subtractive": True,
                },
            ),
            Step(
                label="mixed up to 3999",
                scaffolding="stretch",
                params={"min_value": 10, "max_value": 3999, "direction": "mixed"},
            ),
        ),
    ),
    _template(
        "factor_list",
        "strata.maths.factor_list",
        (
            Step(label="any small", scaffolding="supported", params={"min_value": 2, "max_value": 30, "kind": "any"}),
            Step(
                label="composite",
                scaffolding="independent",
                params={"min_value": 6, "max_value": 80, "kind": "composite"},
            ),
            Step(label="squares", scaffolding="stretch", params={"min_value": 4, "max_value": 200, "kind": "square"}),
            Step(label="primes", scaffolding="stretch", params={"min_value": 2, "max_value": 97, "kind": "prime"}),
        ),
    ),
    _template(
        "prime_list",
        "strata.maths.prime_list",
        (
            Step(
                label="including one bound",
                scaffolding="supported",
                params={"min_first": 1, "max_first": 1, "min_width": 10, "max_width": 25, "include_one": True},
            ),
            Step(
                label="shifted range",
                scaffolding="independent",
                params={"min_first": 10, "max_first": 60, "min_width": 15, "max_width": 30},
            ),
        ),
    ),
    _template(
        "shape_properties",
        "strata.maths.shape_properties",
        (
            Step(label="solids only", scaffolding="supported", params={"mode": "solids"}),
            Step(label="grid only", scaffolding="independent", params={"mode": "grid"}),
            Step(label="mixed", scaffolding="stretch", params={"mode": "mixed"}),
        ),
    ),
    _template(
        "fold_lines",
        "strata.maths.fold_lines",
        (
            Step(
                label="two shapes with colours",
                scaffolding="supported",
                params={"shapes": ["square", "non-square-rectangle"], "require_halves_colours": True},
            ),
            Step(
                label="all shapes angles only",
                scaffolding="independent",
                params={"require_halves_colours": False},
            ),
        ),
        interaction="trace_draw",
    ),
)


@pytest.mark.parametrize("tpl", WAVE2_TEMPLATES, ids=lambda t: t.id)
def test_wave2_generators_pass_draft_sweep(tpl: RoundTemplate) -> None:
    report = verify_template(tpl, _registry(), _ctx(), mode="draft", seeds=200)
    assert report.ok, f"{tpl.id} failed verify_template: {report.issues}"
    assert [i for i in report.issues if i.severity == "error"] == []


def test_wave2_publish_sweep_spot_check() -> None:
    reg = _registry()
    ctx = _ctx()
    for tpl in WAVE2_TEMPLATES:
        report = verify_template(tpl, reg, ctx, mode="publish", seeds=1000)
        assert report.ok, f"{tpl.id} failed publish sweep: {report.issues}"


def test_number_grid_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        NumberGridParams(steps=(0, 2))
    with pytest.raises(ValidationError):
        NumberGridParams(min_start=10, max_start=5)
    with pytest.raises(ValidationError):
        NumberGridParams(min_hidden=5, max_hidden=2)
    with pytest.raises(ValidationError):
        NumberGridParams(rows=1, columns=2, min_hidden=2, max_hidden=2)
    with pytest.raises(ValidationError):
        NumberGridParams(min_start=-1, allow_negative=False)
    with pytest.raises(ValidationError):
        NumberGridParams(rows=2, columns=3, steps=(-10,), min_start=0, max_start=10, allow_negative=False)
    with pytest.raises(ValueError, match="Grid needs"):
        build_number_grid(0, 3, 1, 1)

    grid = build_number_grid(2, 3, 10, 5)
    assert grid == [[10, 15, 20], [25, 30, 35]]
    flat = [cell for row in grid for cell in row]
    assert check_number_grid(flat, [1, 4], 5, "bad").reason == "invalid_value"
    assert check_number_grid(flat, [1, 4], 5, [15]).reason == "wrong_length"
    assert check_number_grid(flat, [], 5, []).reason == "invalid_value"
    assert check_number_grid(flat, [1, 4], 5, [15, 30]).correct is True
    assert check_number_grid(flat, [1, 4], 5, [5, 30]).reason == "reversed_step"
    assert check_number_grid(flat, [1, 4], 5, [20, 30]).reason == "off_by_one_step"
    assert check_number_grid(flat, [1, 4], 5, [11, 30]).reason == "counted_by_one"
    assert check_number_grid(flat, [1, 4], 5, [99, 30]).reason == "grid_mismatch"

    gen = NumberGridGenerator()
    assert gen.verify_round(
        gen.generate(
            _ctx(),
            NumberGridParams(),
            gen.DataModel(),
            Wording(),
            Step(label="s", scaffolding="supported"),
            _rng(0),
        ),
        {"rows": 1, "columns": 2, "start": 0, "step": 2, "flat_expected": [0, 9], "hidden": [0, 1]},
    )
    built = gen.generate(
        _ctx(),
        NumberGridParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    leaked = type(built)(**{**built.__dict__, "stimulus": {"solution": [1]}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_place_value_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        PlaceValueParams(width=2, max_value=100)
    with pytest.raises(ValidationError):
        PlaceValueParams(width=3, min_value=50, max_value=10)
    with pytest.raises(ValidationError):
        PlaceValueParams(width=2, require_internal_zero=True)
    with pytest.raises(ValidationError):
        PlaceValueParams(width=3, min_value=150, max_value=199, require_internal_zero=True)
    with pytest.raises(ValueError, match="out of range"):
        value_to_digits(100, 2)
    assert expanded_form(0) == "0"
    assert expanded_form(305) == "300 + 5"

    assert check_place_value([45], 3, "bad").reason == "invalid_value"
    assert check_place_value([45], 3, []).reason == "wrong_length"
    assert check_place_value([], 3, []).reason == "invalid_value"
    assert check_place_value([45], 3, ["bad"]).reason == "invalid_value"
    assert check_place_value([45], 3, [[4, 5]]).reason == "wrong_width"
    assert check_place_value([45], 3, [[None, 4, 5]], blank_leading_zero=True).correct is True
    assert check_place_value([45], 3, [[None, 4, 5]], blank_leading_zero=False).reason == "leading_blank_disallowed"
    assert check_place_value([305], 3, [[3, None, 5]], blank_leading_zero=True).reason == "missing_digit"
    assert check_place_value([345], 3, [[None, 4, 5]], blank_leading_zero=True).reason == "wrong_value"
    assert check_place_value([45], 3, [[0, "x", 5]]).reason == "invalid_value"
    assert check_place_value([345], 3, [[4, 3, 5]]).reason == "digit_in_wrong_column"
    assert check_place_value([345], 3, [[1, 2, 3]]).reason == "wrong_value"

    gen = PlaceValueGenerator()
    # Sparse internal-zero range triggers deterministic fallback.
    built = gen.generate(
        _ctx(),
        PlaceValueParams(width=3, row_count=1, min_value=100, max_value=109, require_internal_zero=True),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(1),
    )
    assert "0" in str(built.key["values"][0])[1:-1]
    assert gen.verify_round(built, {**built.key, "digit_rows": [[9, 9, 9]]})
    leaked = type(built)(**{**built.__dict__, "stimulus": {"digit_rows": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_number_order_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        NumberOrderParams(min_value=10, max_value=5)
    with pytest.raises(ValidationError):
        NumberOrderParams(min_value=-5, allow_negative=False)
    with pytest.raises(ValidationError):
        NumberOrderParams(count=5, min_value=1, max_value=3, allow_ties=False)

    assert check_number_order([3, 1, 2], False, "bad").reason == "invalid_value"
    assert check_number_order([3, 2, 2], False, [2, 3]).reason == "lost_duplicate"
    assert check_number_order([3, 1, 2], False, [1, 2]).reason == "wrong_length"
    assert check_number_order([3, 1, 2], False, [1, 2, 9]).reason == "wrong_values"
    assert check_number_order([3, 1, 2], False, [1, 2, 3]).correct is True
    assert check_number_order([3, 1, 2], False, [3, 2, 1]).reason == "reversed_order"
    assert check_number_order([-10, 7, -5], False, [-5, 7, -10]).reason == "magnitude_ignores_sign"
    assert check_number_order([3, 1, 2], False, [2, 1, 3]).reason == "out_of_order"

    gen = NumberOrderGenerator()
    built = gen.generate(
        _ctx(),
        NumberOrderParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert gen.verify_round(built, {**built.key, "expected": list(reversed(built.key["expected"]))})
    leaked = type(built)(**{**built.__dict__, "stimulus": {"expected": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_numbers_sort_by_prime_and_by_factor() -> None:
    primes = [v for v in range(0, 20) if eval_predicate(v, {"op": "prime"})]
    assert primes == [2, 3, 5, 7, 11, 13, 17, 19]
    assert [v for v in range(0, 14) if eval_predicate(v, {"op": "factor_of", "value": 12})] == [1, 2, 3, 4, 6, 12]
    with pytest.raises(ValueError, match="positive"):
        eval_predicate(3, {"op": "factor_of", "value": 0})
    with pytest.raises(ValidationError, match="nothing to ask"):  # no number to find the factors of is that small
        ClassificationParams(count=4, min_value=1, max_value=5, predicates=("factor_of",), require_both_nonempty=False)
    gen = ClassificationGenerator()
    for op, labels in (("prime", ("prime", "not prime")), ("factor_of", ("factors of 6", "not factors of 6"))):
        params = ClassificationParams(count=4, min_value=1, max_value=7, predicates=(op,))
        for seed in range(30):
            built = gen.generate(
                _ctx(), params, gen.DataModel(), Wording(), Step(label="s", scaffolding="supported"), _rng(seed)
            )
            assert (built.stimulus["matching_label"], built.stimulus["complement_label"]) == labels
            assert gen.check(built.key, {k: built.key[k] for k in ("matching", "complement")}).correct
            assert min(len(built.key["matching"]), len(built.key["complement"])) >= 2  # one number is no sorting


def test_a_first_sort_is_one_number_then_two() -> None:
    gen = ClassificationGenerator()
    step = Step(label="s", scaffolding="supported")
    with pytest.raises(ValidationError, match="One number fills one box"):
        ClassificationParams(count=1, min_value=1, max_value=9, predicates=("odd",))
    for count, both, sizes in ((1, False, {(0, 1)}), (2, True, {(1, 1)}), (3, True, {(1, 2)})):
        params = ClassificationParams(
            count=count, min_value=1, max_value=9, predicates=("odd", "even"), require_both_nonempty=both
        )
        for seed in range(30):
            built = gen.generate(_ctx(), params, gen.DataModel(), Wording(), step, _rng(seed))
            groups = {k: built.key[k] for k in ("matching", "complement")}
            assert tuple(sorted(map(len, groups.values()))) in sizes
            assert gen.verify_round(built, built.key) == []
            samples = gen.sample_responses(built, built.key)
            assert samples.valid
            assert samples.traps
            assert all(gen.check(built.key, r).correct for r in samples.valid)
            assert not any(gen.check(built.key, t.response).correct for t in samples.traps)


def test_a_small_sort_says_how_many_answers_it_has() -> None:
    gen = ClassificationGenerator()
    step = Step(label="s", scaffolding="supported")
    for both, count, high in ((True, 2, 5), (True, 2, 3), (True, 3, 5), (False, 1, 2), (False, 1, 3), (True, 4, 9)):
        params = ClassificationParams(
            count=count, min_value=1, max_value=high, predicates=("even",), require_both_nonempty=both
        )
        seen = {
            gen.generate(_ctx(), params, gen.DataModel(), Wording(), step, _rng(seed)).answer for seed in range(200)
        }
        said = gen.expected_cardinality(params, gen.DataModel(), step)
        assert said == (len(seen) if len(seen) < 3 else None), (both, count, high)
    one = ClassificationParams(count=1, min_value=1, max_value=9, predicates=("odd",), require_both_nonempty=False)
    built = gen.generate(_ctx(), one, gen.DataModel(), Wording(), step, _rng(1))
    assert built.prompt == "Put the number in odd or even."


def test_classification_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        ClassificationParams(predicates=())
    with pytest.raises(ValidationError):
        ClassificationParams(min_value=10, max_value=5)
    with pytest.raises(ValidationError):
        ClassificationParams(count=10, min_value=1, max_value=5)
    with pytest.raises(ValidationError):
        ClassificationParams(predicates=("two_digit",), min_value=10, max_value=20, require_both_nonempty=True)
    # On 1..5, multiple_of must filter out infeasible divisor 10 so both groups stay non-empty.
    small_mult = ClassificationParams(
        count=4, predicates=("multiple_of",), min_value=1, max_value=5, require_both_nonempty=True
    )
    cgen = ClassificationGenerator()
    for s in range(50):
        cb = cgen.generate(
            _ctx(), small_mult, cgen.DataModel(), Wording(), Step(label="s", scaffolding="supported"), _rng(s)
        )
        assert cb.key["matching"]
        assert cb.key["complement"]
        assert cb.key["predicate"]["value"] != 10
    one = ClassificationParams(count=4, min_value=1, max_value=5, predicates=("lt",))
    assert {  # a box takes one only where the range has no second number for it
        min(len(b.key["matching"]), len(b.key["complement"]))
        for b in (
            cgen.generate(_ctx(), one, cgen.DataModel(), Wording(), Step(label="s", scaffolding="supported"), _rng(s))
            for s in range(50)
        )
    } <= {1, 2}
    with pytest.raises(ValueError, match="positive"):
        eval_predicate(6, {"op": "multiple_of", "value": 0})
    with pytest.raises(ValueError, match="Unknown predicate"):
        eval_predicate(6, {"op": "perfect"})
    with pytest.raises(ValueError, match="Unknown predicate"):
        describe_predicate({"op": "perfect"})
    assert eval_predicate(24, {"op": "contains_digit", "value": 2}) is True
    assert eval_predicate(24, {"op": "le", "value": 24}) is True
    assert eval_predicate(24, {"op": "ge", "value": 24}) is True
    assert eval_predicate(24, {"op": "gt", "value": 20}) is True
    assert describe_predicate({"op": "multiple_of", "value": 3}) == "multiples of 3"

    src = [1, 2, 3, 4]
    pred = {"op": "even"}
    assert check_classification(src, pred, "bad", []).reason == "invalid_value"
    assert check_classification(src, pred, [2, 2], [1, 3, 4]).reason == "duplicate_item"
    assert check_classification(src, pred, [2], [1, 3]).reason == "missing_item"
    assert check_classification(src, pred, [2, 4, 6], [1, 3]).reason == "extra_item"
    assert check_classification(src, pred, [4, 2], [3, 1]).correct is True
    assert check_classification(src, pred, [1, 3], [2, 4]).reason == "swapped_groups"
    assert check_classification(src, pred, [2, 3], [1, 4]).reason == "wrong_group"

    gen = ClassificationGenerator()
    built = gen.generate(
        _ctx(),
        ClassificationParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert gen.verify_round(built, {**built.key, "values": [1, 1]})
    assert gen.verify_round(built, {**built.key, "matching": []})
    leaked = type(built)(**{**built.__dict__, "stimulus": {"matching": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_branching_arrows_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        BranchingArrowsParams(operations=())
    with pytest.raises(ValidationError):
        BranchingArrowsParams(min_start=20, max_start=10)
    with pytest.raises(ValidationError):
        BranchingArrowsParams(min_branches=5, max_branches=3)
    with pytest.raises(ValidationError):
        BranchingArrowsParams(operations=("/",), min_start=0, max_start=1)
    with pytest.raises(ValidationError):
        BranchingArrowsParams(operations=("/",), min_start=11, max_start=11, max_mul_div=9)
    assert apply_branch_op(10, "/", 3) is None
    assert apply_branch_op(5, "-", 9) is None
    with pytest.raises(ValueError, match="Unknown operator"):
        apply_branch_op(5, "%", 2)

    branches = [{"op": "+", "operand": 5}, {"op": "*", "operand": 2}]
    assert check_branching_arrows(10, branches, [0, 1], "bad").reason == "invalid_value"
    assert check_branching_arrows(10, branches, [0, 1], [15]).reason == "wrong_length"
    assert check_branching_arrows(10, branches, [], []).reason == "invalid_value"
    assert check_branching_arrows(10, [{"op": "/", "operand": 3}], [0], [3]).reason == "invalid_value"
    assert check_branching_arrows(10, branches, [0, 1], [15, 20]).correct is True
    assert check_branching_arrows(10, branches, [0, 1], [15, 30]).reason == "chained_instead_of_branched"
    assert check_branching_arrows(10, branches, [0, 1], [15, 99]).reason == "wrong_value"

    gen = BranchingArrowsGenerator()
    # Division-only mode picks a start with a divisor in 2..max_mul_div and never emits '/ 1'.
    built_div = gen.generate(
        _ctx(),
        BranchingArrowsParams(operations=("/",), min_start=11, max_start=12, min_branches=2, max_branches=2),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert built_div.key["start"] == 12
    assert all(br["operand"] >= 2 for br in built_div.key["branches"])
    assert gen.verify_round(built_div, {**built_div.key, "results": [1, 2]})
    assert gen.verify_round(built_div, {**built_div.key, "hidden_indices": [1, 0]})
    leaked = type(built_div)(**{**built_div.__dict__, "stimulus": {"results": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built_div.key))


def test_missing_digit_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        MissingDigitParams(min_hidden=4, max_hidden=2)
    with pytest.raises(ValidationError):
        MissingDigitParams(width=3, use_all_digits=True)
    with pytest.raises(ValidationError):
        MissingDigitParams(width=4, use_all_digits=True, require_carry="never")
    with pytest.raises(ValidationError):
        MissingDigitParams(width=4, use_all_digits=True, hide_rows="addends")

    assert solve_missing_digit([[1, 2]], [3, 4]) is None
    assert solve_missing_digit([[1, 2], [3, 4]], [4, 6]) is None
    assert solve_missing_digit([[None, 2], [1, 3]], [3, 5]) == [2]
    assert (
        solve_missing_digit(
            [[0, None, None, None], [0, None, None, None]], [None, None, None, None], use_all_digits=True
        )
        is not None
    )
    # Multiple valid completions accepted.
    assert check_missing_digit([[None, 2], [None, 3]], [5, 5], [2, 3]).correct is True
    assert check_missing_digit([[None, 2], [None, 3]], [5, 5], [1, 4]).correct is True
    assert check_missing_digit([[None, 2], [1, 3]], [3, 5], "bad").reason == "invalid_value"
    assert check_missing_digit([[None, 2], [1, 3]], [3, 5], []).reason == "wrong_length"
    assert check_missing_digit([[None, 2], [1, 3]], [3, 5], [10]).reason == "digit_out_of_range"
    assert check_missing_digit([[1, 7], [1, 8]], [2, None], [5]).reason == "missing_carry"
    assert check_missing_digit([[None, 2], [1, 3]], [3, 5], [9]).reason == "sum_mismatch"
    assert (
        check_missing_digit(
            [[0, None, None, None], [0, None, None, None]],
            [None, None, None, None],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            use_all_digits=True,
        ).reason
        == "leading_zero"
    )
    assert (
        check_missing_digit(
            [[0, None, None, None], [0, None, None, None]],
            [None, None, None, None],
            [2, 2, 6, 7, 8, 9, 1, 0, 3, 5],
            use_all_digits=True,
        ).reason
        == "repeated_or_missing_digit"
    )

    gen = MissingDigitGenerator()
    built = gen.generate(
        _ctx(),
        MissingDigitParams(width=3, hide_rows="mixed"),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(3),
    )
    assert gen.verify_round(
        built, {**built.key, "solution": [((built.key["solution"][0] + 1) % 10), *built.key["solution"][1:]]}
    )
    leaked = type(built)(**{**built.__dict__, "stimulus": {"solution": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_measurement_conversion_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        MeasurementConversionParams(dimensions=())
    with pytest.raises(ValidationError):
        MeasurementConversionParams(min_count=4, max_count=2)
    with pytest.raises(ValidationError):
        MeasurementConversionParams(min_value=10, max_value=5)
    with pytest.raises(ValidationError):
        MeasurementConversionParams(
            dimensions=("mass",), direction="to_larger", min_value=1, max_value=50, require_integer_result=True
        )
    bounded_conv = MeasurementConversionParams(
        dimensions=("length",), direction="to_larger", min_value=1, max_value=800, require_integer_result=True
    )
    mgen = MeasurementConversionGenerator()
    for s in range(50):
        mb = mgen.generate(
            _ctx(), bounded_conv, mgen.DataModel(), Wording(), Step(label="s", scaffolding="supported"), _rng(s)
        )
        assert all(1 <= int(v) <= 800 for v in mb.key["values"])
    with pytest.raises(ValueError, match="Invalid conversion"):
        convert_amount("length", "cm", "cm", 5)

    assert format_decimal(Decimal("1.500")) == "1.5"
    assert format_decimal(Decimal("100.0")) == "100"
    assert convert_amount("money", "p", "£", 250) == Decimal("2.5")
    assert check_measurement_conversion("length", "m", "cm", [2], "bad").reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2, 3], [200]).reason == "wrong_length"
    assert check_measurement_conversion("length", "m", "cm", [], []).reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2], [True]).reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2], ["1E+999999999"]).reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2], ["NaN"]).reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2], [""]).reason == "invalid_value"
    assert check_measurement_conversion("length", "m", "cm", [2], [200.0]).correct is True
    assert check_measurement_conversion("length", "m", "cm", [2], ["200"]).correct is True
    assert check_measurement_conversion("length", "m", "cm", [2], ["0.02"]).reason == "inverse_conversion"
    assert check_measurement_conversion("length", "m", "cm", [2], ["20"]).reason == "wrong_power_of_ten"
    assert check_measurement_conversion("length", "m", "cm", [2], ["350"]).reason == "conversion_mismatch"

    gen = MeasurementConversionGenerator()
    built = gen.generate(
        _ctx(),
        MeasurementConversionParams(),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(2),
    )
    assert gen.verify_round(built, {**built.key, "expected": ["999"] * len(built.key["expected"])})
    leaked = type(built)(**{**built.__dict__, "stimulus": {"expected": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_roman_numerals_edge_cases_and_validation() -> None:
    with pytest.raises(ValidationError):
        RomanNumeralsParams(min_value=20, max_value=10)
    with pytest.raises(ValidationError):
        RomanNumeralsParams(min_count=4, max_count=2)
    with pytest.raises(ValidationError):
        RomanNumeralsParams(min_value=1, max_value=3, require_subtractive=True)
    with pytest.raises(ValueError, match=r"1\.\.3999"):
        int_to_roman(0)
    assert int_to_roman(1999) == "MCMXCIX"
    assert roman_to_int(" mcmxcix ") == 1999
    assert roman_to_int("IIII") is None
    assert roman_to_int("IC") is None
    assert roman_to_int("") is None
    assert roman_to_int("MMMM") is None

    assert check_roman_numerals([4], True, "bad").reason == "invalid_value"
    assert check_roman_numerals([4], True, []).reason == "wrong_length"
    assert check_roman_numerals([], True, []).reason == "invalid_value"
    assert check_roman_numerals([4], True, [4]).reason == "invalid_value"
    assert check_roman_numerals([4], True, ["ABC"]).reason == "invalid_numeral"
    assert check_roman_numerals([4], True, [" iv "]).correct is True
    assert check_roman_numerals([4], True, ["IIII"]).reason == "non_subtractive"
    assert check_roman_numerals([99], True, ["IC"]).reason == "non_canonical"
    assert check_roman_numerals([4], True, ["VI"]).reason == "wrong_value"
    assert check_roman_numerals([9], False, ["9"]).reason == "invalid_value"
    assert check_roman_numerals([9], False, [9]).correct is True
    assert check_roman_numerals([9], False, [11]).reason == "added_subtractive_pair"
    assert check_roman_numerals([9], False, [8]).reason == "wrong_value"

    gen = RomanNumeralsGenerator()
    built = gen.generate(
        _ctx(),
        RomanNumeralsParams(direction="to_roman"),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(1),
    )
    assert gen.verify_round(built, {**built.key, "expected": ["BAD"] * len(built.key["expected"])})
    built_from = gen.generate(
        _ctx(),
        RomanNumeralsParams(direction="from_roman"),
        gen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(1),
    )
    assert gen.verify_round(built_from, {**built_from.key, "expected": [0] * len(built_from.key["expected"])})
    leaked = type(built)(**{**built.__dict__, "stimulus": {"expected": []}})
    assert any("leak" in msg for msg in gen.verify_round(leaked, built.key))


def test_factor_list_and_prime_list_edge_cases() -> None:
    with pytest.raises(ValidationError):
        FactorListParams(min_value=20, max_value=10)
    with pytest.raises(ValidationError):
        FactorListParams(min_value=2, max_value=3, kind="square")
    with pytest.raises(ValueError, match="positive integer"):
        positive_factors(0)
    assert positive_factors(36) == [1, 2, 3, 4, 6, 9, 12, 18, 36]
    assert check_factor_list(12, "bad").reason == "invalid_value"
    assert check_factor_list(12, [0, 1, 12]).reason == "non_positive_factor"
    assert check_factor_list(12, [1, 2, 2, 3, 4, 6, 12]).reason == "duplicate_factor"
    assert check_factor_list(12, [1, 2, 5, 12]).reason == "non_factor"
    assert check_factor_list(12, [2, 3, 4, 6]).reason == "missing_endpoint"
    assert check_factor_list(12, [1, 2, 4, 6, 12]).reason == "missing_factor"
    assert check_factor_list(12, [12, 6, 4, 3, 2, 1]).correct is True

    fgen = FactorListGenerator()
    fbuilt = fgen.generate(
        _ctx(),
        FactorListParams(),
        fgen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert fgen.verify_round(fbuilt, {**fbuilt.key, "factors": [1]})
    assert any(
        "leak" in msg
        for msg in fgen.verify_round(type(fbuilt)(**{**fbuilt.__dict__, "stimulus": {"factors": []}}), fbuilt.key)
    )

    with pytest.raises(ValidationError):
        PrimeListParams(min_first=30, max_first=10)
    with pytest.raises(ValidationError):
        PrimeListParams(min_width=20, max_width=10)
    with pytest.raises(ValidationError):
        PrimeListParams(min_first=2, max_first=10, include_one=True)
    with pytest.raises(ValidationError):
        PrimeListParams(min_first=1, max_first=10, include_one=True)
    with pytest.raises(ValueError, match="first"):
        primes_in_range(20, 10)
    assert is_prime(1) is False
    assert is_prime(2) is True
    assert is_prime(9) is False
    assert primes_in_range(1, 15) == [2, 3, 5, 7, 11, 13]
    assert check_prime_list(1, 10, "bad").reason == "invalid_value"
    assert check_prime_list(1, 10, [1, 2, 3, 5, 7]).reason == "included_one"
    assert check_prime_list(2, 10, [2, 2, 3, 5, 7]).reason == "duplicate_prime"
    assert check_prime_list(2, 10, [2, 3, 5, 7, 11]).reason == "out_of_range"
    assert check_prime_list(2, 10, [2, 3, 4, 5, 7]).reason == "included_composite"
    assert check_prime_list(2, 10, [7, 5, 3, 2]).reason == "not_increasing"
    assert check_prime_list(2, 10, [2, 3, 5]).reason == "missing_prime"
    assert check_prime_list(2, 10, [2, 3, 5, 7]).correct is True

    pgen = PrimeListGenerator()
    pbuilt = pgen.generate(
        _ctx(),
        PrimeListParams(),
        pgen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert pgen.verify_round(pbuilt, {**pbuilt.key, "primes": [1]})
    assert any(
        "leak" in msg
        for msg in pgen.verify_round(type(pbuilt)(**{**pbuilt.__dict__, "stimulus": {"primes": []}}), pbuilt.key)
    )


def test_shape_properties_and_fold_lines_edge_cases() -> None:
    with pytest.raises(ValidationError):
        ShapePropertiesParams(mode="solids", solids=())
    with pytest.raises(ValidationError):
        ShapePropertiesParams(mode="grid", grids=())
    with pytest.raises(ValidationError):
        ShapePropertiesParams(mode="grid", grids=(("101",),))  # disconnected
    with pytest.raises(ValueError, match="Unsupported solid"):
        solid_property_count("sphere", "faces")
    with pytest.raises(ValueError, match="Unsupported grid"):
        grid_property_count(("11",), "volume")
    for bad_rows in ((), ("111111111",), ("1", "11"), ("12",), ("00", "11"), ("01", "01")):
        with pytest.raises(ValueError, match=r"Grid|Occupied"):
            validate_grid_rows(bad_rows)

    # Hollow narrow-connector shape from learning-research #88: area=11, perimeter=24.
    connector = ("11111", "00100", "11111")
    assert grid_property_count(connector, "area") == 11
    assert grid_property_count(connector, "perimeter") == 24
    assert check_shape_property("unit-grid", "perimeter", connector, True).reason == "invalid_value"
    assert check_shape_property("unit-grid", "perimeter", connector, 24).correct is True
    assert check_shape_property("unit-grid", "perimeter", connector, 11).reason == "confused_area_and_perimeter"
    assert check_shape_property("unit-grid", "perimeter", connector, 16).reason == "bounding_box_perimeter"
    assert check_shape_property("unit-grid", "area", connector, 15).reason == "bounding_box_area"
    assert check_shape_property("unit-grid", "area", connector, 99).reason == "wrong_count"

    assert solid_property_count("triangular-prism", "faces") == 5
    assert solid_property_count("triangular-prism", "vertices") == 6
    assert solid_property_count("triangular-prism", "edges") == 9
    assert solid_property_count("square-based-pyramid", "faces") == 5
    assert solid_property_count("square-based-pyramid", "edges") == 8
    assert check_shape_property("cube", "faces", [], 6).correct is True
    assert check_shape_property("cube", "faces", [], 12).reason == "confused_with_edges"
    assert check_shape_property("cube", "faces", [], 99).reason == "wrong_count"

    sgen = ShapePropertiesGenerator()
    sbuilt = sgen.generate(
        _ctx(),
        ShapePropertiesParams(mode="solids"),
        sgen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert sgen.verify_round(sbuilt, {**sbuilt.key, "expected": 999})
    assert any(
        "leak" in msg
        for msg in sgen.verify_round(type(sbuilt)(**{**sbuilt.__dict__, "stimulus": {"expected": 0}}), sbuilt.key)
    )

    with pytest.raises(ValidationError):
        FoldLinesParams(shapes=())
    with pytest.raises(ValueError, match="Unsupported symmetry"):
        expected_fold_angles("circle")
    assert expected_fold_angles("equilateral-triangle") == (0, 60, 120)
    assert check_fold_lines("non-square-rectangle", "bad").reason == "invalid_value"
    assert check_fold_lines("non-square-rectangle", []).reason == "wrong_count"
    assert check_fold_lines("non-square-rectangle", ["not-a-dict"]).reason == "invalid_value"
    assert (
        check_fold_lines("non-square-rectangle", [{"angle": True, "colours": ["red", "blue"]}]).reason
        == "invalid_value"
    )
    assert (
        check_fold_lines("non-square-rectangle", [{"angle": 0, "colours": ["red", "red"]}]).reason == "invalid_colours"
    )
    assert (
        check_fold_lines(
            "non-square-rectangle",
            [{"angle": 0, "colours": ["red", "blue"]}, {"angle": 180, "colours": ["blue", "red"]}],
        ).reason
        == "duplicate_axis"
    )
    assert check_fold_lines("non-square-rectangle", [{"angle": 0, "colours": ["red", "blue"]}]).reason == "wrong_count"
    assert (
        check_fold_lines(
            "non-square-rectangle",
            [{"angle": 0, "colours": ["red", "blue"]}, {"angle": 45, "colours": ["blue", "red"]}],
        ).reason
        == "invalid_axis"
    )
    assert (
        check_fold_lines(
            "non-square-rectangle",
            [{"angle": 0, "colours": ["red", "blue"]}, {"angle": 270, "colours": ["blue", "red"]}],
        ).correct
        is True
    )

    flgen = FoldLinesGenerator()
    flbuilt = flgen.generate(
        _ctx(),
        FoldLinesParams(),
        flgen.DataModel(),
        Wording(),
        Step(label="s", scaffolding="supported"),
        _rng(0),
    )
    assert flgen.verify_round(flbuilt, {**flbuilt.key, "angles": [0]})
    assert any(
        "leak" in msg
        for msg in flgen.verify_round(type(flbuilt)(**{**flbuilt.__dict__, "stimulus": {"angles": []}}), flbuilt.key)
    )
