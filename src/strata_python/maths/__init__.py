"""Product-neutral MEP maths exercise generators and pure `Verdict` checkers.

Every generator implements `strata_python.templates.Generator` (with `sample_responses` and `verify_round`) and emits
JSON-serialisable `BuiltRound` payloads whose `stimulus` never leaks answer keys."""

from __future__ import annotations

from strata_python.maths.arrange_pieces import ArrangePiecesGenerator
from strata_python.maths.arrow_diagram import ArrowDiagramGenerator
from strata_python.maths.bar_model import BarModelGenerator, BarModelParams, check_bar_model
from strata_python.maths.branching_arrows import (
    BranchingArrowsGenerator,
    BranchingArrowsParams,
    apply_branch_op,
    check_branching_arrows,
)
from strata_python.maths.calendar_days import CalendarDaysGenerator
from strata_python.maths.chance_lists import ChanceListsGenerator
from strata_python.maths.classification import (
    ClassificationGenerator,
    ClassificationParams,
    check_classification,
    describe_predicate,
    eval_predicate,
)
from strata_python.maths.coin_model import CoinModelGenerator
from strata_python.maths.column_addition import (
    ColumnAdditionGenerator,
    ColumnAdditionParams,
    check_column_addition,
    check_column_subtraction,
    compute_carries,
    sum_without_carries,
)
from strata_python.maths.combinations import CombinationsGenerator
from strata_python.maths.comparison_count import ComparisonCountGenerator
from strata_python.maths.comparison_signs import (
    ComparisonSignsGenerator,
    ComparisonSignsParams,
    check_comparison_signs,
    expected_signs,
)
from strata_python.maths.diagram_entry import DiagramEntryGenerator
from strata_python.maths.draw_cut import DrawCutGenerator
from strata_python.maths.equation_from_picture import EquationFromPictureGenerator
from strata_python.maths.fact_family import (
    FactFamilyGenerator,
    FactFamilyParams,
    check_fact_family,
    expected_fact_family,
)
from strata_python.maths.factor_list import (
    FactorListGenerator,
    FactorListParams,
    check_factor_list,
    positive_factors,
)
from strata_python.maths.feedback import maths_feedback
from strata_python.maths.fold_lines import (
    SYMMETRY_STEPS,
    FoldLinesGenerator,
    FoldLinesParams,
    check_fold_lines,
    expected_fold_angles,
)
from strata_python.maths.fraction_shading import (
    FractionShadingGenerator,
    FractionShadingParams,
    check_fraction_shading,
)
from strata_python.maths.game_engine import GameEngineGenerator
from strata_python.maths.grid_work import GridWorkGenerator
from strata_python.maths.growing_pattern import GrowingPatternGenerator
from strata_python.maths.inequality_set import InequalitySetGenerator
from strata_python.maths.interactions import (
    BasketGenerator,
    CrosswordGenerator,
    HeardCountGenerator,
    MarkCorrectGenerator,
    RoundRouteGenerator,
)
from strata_python.maths.manipulatives import ManipulativesGenerator
from strata_python.maths.measure_compare import MeasureCompareGenerator
from strata_python.maths.measurement_conversion import (
    UNITS,
    MeasurementConversionGenerator,
    MeasurementConversionParams,
    check_measurement_conversion,
    convert_amount,
    format_decimal,
)
from strata_python.maths.mirror_fold import MirrorFoldGenerator
from strata_python.maths.missing_digit import (
    MissingDigitGenerator,
    MissingDigitParams,
    check_missing_digit,
    solve_missing_digit,
)
from strata_python.maths.missing_equation import (
    MissingEquationGenerator,
    MissingEquationParams,
    check_missing_equation,
)
from strata_python.maths.number_grid import (
    NumberGridGenerator,
    NumberGridParams,
    build_number_grid,
    check_number_grid,
)
from strata_python.maths.number_line_marking import NumberLineMarkingGenerator
from strata_python.maths.number_order import (
    NumberOrderGenerator,
    NumberOrderParams,
    check_number_order,
)
from strata_python.maths.number_pyramid import (
    NumberPyramidGenerator,
    NumberPyramidParams,
    build_pyramid,
    check_pyramid,
    solve_pyramid,
)
from strata_python.maths.number_sequence import (
    NumberSequenceGenerator,
    NumberSequenceParams,
    check_number_sequence,
)
from strata_python.maths.operation_chain import (
    OperationChainGenerator,
    OperationChainParams,
    check_operation_chain,
    run_chain,
)
from strata_python.maths.own_sort import OwnSortGenerator
from strata_python.maths.part_whole import PartWholeGenerator
from strata_python.maths.path_count import PathCountGenerator
from strata_python.maths.pattern_continue import PatternContinueGenerator
from strata_python.maths.pen_canvas import PenCanvasGenerator
from strata_python.maths.place_value import (
    PlaceValueGenerator,
    PlaceValueParams,
    check_place_value,
    expanded_form,
    value_to_digits,
)
from strata_python.maths.position_ordinal import PositionOrdinalGenerator
from strata_python.maths.prime_list import (
    PrimeListGenerator,
    PrimeListParams,
    check_prime_list,
    is_prime,
    primes_in_range,
)
from strata_python.maths.product_puzzles import ProductPuzzleGenerator
from strata_python.maths.roman_numerals import (
    RomanNumeralsGenerator,
    RomanNumeralsParams,
    check_roman_numerals,
    int_to_roman,
    roman_to_int,
)
from strata_python.maths.rubric_marker import RubricMarkerGenerator
from strata_python.maths.rule_rewrite import RuleRewriteGenerator
from strata_python.maths.ruler import RulerGenerator
from strata_python.maths.sequence_rule import SequenceRuleGenerator
from strata_python.maths.shape_attributes import ShapeAttributesGenerator
from strata_python.maths.shape_properties import (
    GRID_SEEDS,
    SOLID_SHAPES,
    ShapePropertiesGenerator,
    ShapePropertiesParams,
    check_shape_property,
    grid_property_count,
    solid_property_count,
    validate_grid_rows,
)
from strata_python.maths.spoken_answer import SpokenAnswerGenerator
from strata_python.maths.value_entry import ValueEntryGenerator
from strata_python.maths.word_problem_story import WordProblemStoryGenerator
from strata_python.templates.model import Generator, GeneratorRegistry

MATHS_GENERATORS: tuple[Generator, ...] = (
    NumberPyramidGenerator(),
    BarModelGenerator(),
    FactFamilyGenerator(),
    ColumnAdditionGenerator(),
    MissingEquationGenerator(),
    ComparisonSignsGenerator(),
    NumberSequenceGenerator(),
    OperationChainGenerator(),
    FractionShadingGenerator(),
    NumberGridGenerator(),
    PlaceValueGenerator(),
    NumberOrderGenerator(),
    ClassificationGenerator(),
    BranchingArrowsGenerator(),
    MissingDigitGenerator(),
    MeasurementConversionGenerator(),
    RomanNumeralsGenerator(),
    FactorListGenerator(),
    PrimeListGenerator(),
    ShapePropertiesGenerator(),
    FoldLinesGenerator(),
    ArrowDiagramGenerator(),
    CalendarDaysGenerator(),
    CoinModelGenerator(),
    ComparisonCountGenerator(),
    EquationFromPictureGenerator(),
    GameEngineGenerator(),
    InequalitySetGenerator(),
    ManipulativesGenerator(),
    MeasureCompareGenerator(),
    NumberLineMarkingGenerator(),
    PartWholeGenerator(),
    PathCountGenerator(),
    PatternContinueGenerator(),
    PenCanvasGenerator(),
    PositionOrdinalGenerator(),
    RubricMarkerGenerator(),
    RuleRewriteGenerator(),
    SequenceRuleGenerator(),
    SpokenAnswerGenerator(),
    ShapeAttributesGenerator(),
    GridWorkGenerator(),
    CombinationsGenerator(),
    GrowingPatternGenerator(),
    MirrorFoldGenerator(),
    WordProblemStoryGenerator(),
    RulerGenerator(),
    DrawCutGenerator(),
    ArrangePiecesGenerator(),
    ChanceListsGenerator(),
    OwnSortGenerator(),
    HeardCountGenerator(),
    MarkCorrectGenerator(),
    BasketGenerator(),
    CrosswordGenerator(),
    RoundRouteGenerator(),
    ProductPuzzleGenerator(),
    ValueEntryGenerator(),
    DiagramEntryGenerator(),
)


def all_generators() -> tuple[Generator, ...]:
    """Return every built-in `strata.maths.*@1` generator."""
    return MATHS_GENERATORS


def register_maths_generators(registry: GeneratorRegistry) -> None:
    """Register all built-in `strata.maths.*@1` generators on `registry`."""
    for gen in MATHS_GENERATORS:
        registry.register(gen)


__all__ = [
    "GRID_SEEDS",
    "MATHS_GENERATORS",
    "SOLID_SHAPES",
    "SYMMETRY_STEPS",
    "UNITS",
    "ArrangePiecesGenerator",
    "ArrowDiagramGenerator",
    "BarModelGenerator",
    "BarModelParams",
    "BasketGenerator",
    "BranchingArrowsGenerator",
    "BranchingArrowsParams",
    "CalendarDaysGenerator",
    "ChanceListsGenerator",
    "ClassificationGenerator",
    "ClassificationParams",
    "CoinModelGenerator",
    "ColumnAdditionGenerator",
    "ColumnAdditionParams",
    "CombinationsGenerator",
    "ComparisonCountGenerator",
    "ComparisonSignsGenerator",
    "ComparisonSignsParams",
    "CrosswordGenerator",
    "DiagramEntryGenerator",
    "DrawCutGenerator",
    "EquationFromPictureGenerator",
    "FactFamilyGenerator",
    "FactFamilyParams",
    "FactorListGenerator",
    "FactorListParams",
    "FoldLinesGenerator",
    "FoldLinesParams",
    "FractionShadingGenerator",
    "FractionShadingParams",
    "GameEngineGenerator",
    "GridWorkGenerator",
    "GrowingPatternGenerator",
    "HeardCountGenerator",
    "InequalitySetGenerator",
    "ManipulativesGenerator",
    "MarkCorrectGenerator",
    "MeasureCompareGenerator",
    "MeasurementConversionGenerator",
    "MeasurementConversionParams",
    "MirrorFoldGenerator",
    "MissingDigitGenerator",
    "MissingDigitParams",
    "MissingEquationGenerator",
    "MissingEquationParams",
    "NumberGridGenerator",
    "NumberGridParams",
    "NumberLineMarkingGenerator",
    "NumberOrderGenerator",
    "NumberOrderParams",
    "NumberPyramidGenerator",
    "NumberPyramidParams",
    "NumberSequenceGenerator",
    "NumberSequenceParams",
    "OperationChainGenerator",
    "OperationChainParams",
    "OwnSortGenerator",
    "PartWholeGenerator",
    "PathCountGenerator",
    "PatternContinueGenerator",
    "PenCanvasGenerator",
    "PlaceValueGenerator",
    "PlaceValueParams",
    "PositionOrdinalGenerator",
    "PrimeListGenerator",
    "PrimeListParams",
    "ProductPuzzleGenerator",
    "RomanNumeralsGenerator",
    "RomanNumeralsParams",
    "RoundRouteGenerator",
    "RubricMarkerGenerator",
    "RuleRewriteGenerator",
    "RulerGenerator",
    "SequenceRuleGenerator",
    "ShapeAttributesGenerator",
    "ShapePropertiesGenerator",
    "ShapePropertiesParams",
    "SpokenAnswerGenerator",
    "ValueEntryGenerator",
    "WordProblemStoryGenerator",
    "all_generators",
    "apply_branch_op",
    "build_number_grid",
    "build_pyramid",
    "check_bar_model",
    "check_branching_arrows",
    "check_classification",
    "check_column_addition",
    "check_column_subtraction",
    "check_comparison_signs",
    "check_fact_family",
    "check_factor_list",
    "check_fold_lines",
    "check_fraction_shading",
    "check_measurement_conversion",
    "check_missing_digit",
    "check_missing_equation",
    "check_number_grid",
    "check_number_order",
    "check_number_sequence",
    "check_operation_chain",
    "check_place_value",
    "check_prime_list",
    "check_pyramid",
    "check_roman_numerals",
    "check_shape_property",
    "compute_carries",
    "convert_amount",
    "describe_predicate",
    "eval_predicate",
    "expanded_form",
    "expected_fact_family",
    "expected_fold_angles",
    "expected_signs",
    "format_decimal",
    "grid_property_count",
    "int_to_roman",
    "is_prime",
    "maths_feedback",
    "positive_factors",
    "primes_in_range",
    "register_maths_generators",
    "roman_to_int",
    "run_chain",
    "solid_property_count",
    "solve_missing_digit",
    "solve_pyramid",
    "sum_without_carries",
    "validate_grid_rows",
    "value_to_digits",
]
