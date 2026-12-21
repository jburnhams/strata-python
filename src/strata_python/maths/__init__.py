"""Product-neutral MEP maths exercise generators and pure `Verdict` checkers.

Every generator implements `strata_python.templates.Generator` (with `sample_responses` and `verify_round`) and emits
JSON-serialisable `BuiltRound` payloads whose `stimulus` never leaks answer keys."""

from __future__ import annotations

from strata_python.maths.bar_model import BarModelGenerator, BarModelParams, check_bar_model
from strata_python.maths.column_addition import (
    ColumnAdditionGenerator,
    ColumnAdditionParams,
    check_column_addition,
    compute_carries,
    sum_without_carries,
)
from strata_python.maths.comparison_signs import (
    ComparisonSignsGenerator,
    ComparisonSignsParams,
    check_comparison_signs,
    expected_signs,
)
from strata_python.maths.fact_family import (
    FactFamilyGenerator,
    FactFamilyParams,
    check_fact_family,
    expected_fact_family,
)
from strata_python.maths.fraction_shading import (
    FractionShadingGenerator,
    FractionShadingParams,
    check_fraction_shading,
)
from strata_python.maths.missing_equation import (
    MissingEquationGenerator,
    MissingEquationParams,
    check_missing_equation,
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
)


def register_maths_generators(registry: GeneratorRegistry) -> None:
    """Register all built-in `strata.maths.*@1` generators on `registry`."""
    for gen in MATHS_GENERATORS:
        registry.register(gen)


__all__ = [
    "MATHS_GENERATORS",
    "BarModelGenerator",
    "BarModelParams",
    "ColumnAdditionGenerator",
    "ColumnAdditionParams",
    "ComparisonSignsGenerator",
    "ComparisonSignsParams",
    "FactFamilyGenerator",
    "FactFamilyParams",
    "FractionShadingGenerator",
    "FractionShadingParams",
    "MissingEquationGenerator",
    "MissingEquationParams",
    "NumberPyramidGenerator",
    "NumberPyramidParams",
    "NumberSequenceGenerator",
    "NumberSequenceParams",
    "OperationChainGenerator",
    "OperationChainParams",
    "build_pyramid",
    "check_bar_model",
    "check_column_addition",
    "check_comparison_signs",
    "check_fact_family",
    "check_fraction_shading",
    "check_missing_equation",
    "check_number_sequence",
    "check_operation_chain",
    "check_pyramid",
    "compute_carries",
    "expected_fact_family",
    "expected_signs",
    "register_maths_generators",
    "run_chain",
    "solve_pyramid",
    "sum_without_carries",
]
