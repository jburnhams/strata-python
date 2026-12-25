"""Reusable 3D solid and unit-grid shape properties generator and `Verdict` checker (`strata.maths.shape_properties@1`).

Matches the `shape-properties` exercise family: derive faces, vertices, and edges from prism/pyramid topology (never
lookup tables), and derive area and perimeter (including internal cavity/concave edges) from tight four-neighbour
connected binary unit-grid rows."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "GRID_SEEDS",
    "SOLID_SHAPES",
    "ShapePropertiesGenerator",
    "ShapePropertiesParams",
    "check_shape_property",
    "grid_property_count",
    "solid_property_count",
    "validate_grid_rows",
]

SolidShape = Literal["cube", "tall-cuboid", "thin-cuboid", "triangular-prism", "square-based-pyramid"]
SolidProperty = Literal["faces", "vertices", "edges"]
GridProperty = Literal["area", "perimeter"]

SOLID_SHAPES: tuple[SolidShape, ...] = (
    "cube",
    "tall-cuboid",
    "thin-cuboid",
    "triangular-prism",
    "square-based-pyramid",
)
SOLID_PROPERTIES: tuple[SolidProperty, ...] = ("faces", "vertices", "edges")
GRID_PROPERTIES: tuple[GridProperty, ...] = ("area", "perimeter")
GRID_SHAPE = "unit-grid"

# Topology + base polygon side count; the two cuboids remain distinct shape identities for source traceability.
_SOLID_TOPOLOGY: dict[str, tuple[Literal["prism", "pyramid"], int]] = {
    "cube": ("prism", 4),
    "tall-cuboid": ("prism", 4),
    "thin-cuboid": ("prism", 4),
    "triangular-prism": ("prism", 3),
    "square-based-pyramid": ("pyramid", 4),
}

# Verified tight four-neighbour connected grid polyominoes (rectangles, L/T/U shapes, narrow connector, stairs).
GRID_SEEDS: tuple[tuple[str, ...], ...] = (
    ("1111", "1111", "1111", "1111"),
    ("11", "11", "11", "11"),
    ("1100", "1100", "1111", "1111"),
    ("11111", "00100", "11111"),
    ("101", "111", "111", "010"),
    ("001", "011", "110"),
    ("111111",),
    ("11", "11", "11"),
    ("0001", "0001", "1111"),
    ("0110", "1111"),
    ("010", "010", "010", "111"),
    ("010", "111", "010", "010"),
    ("01", "11", "11", "10"),
    ("001", "011", "111"),
    ("0011", "0110", "1100"),
    ("011", "110", "110"),
    ("11", "10", "10", "11"),
)

_MAX_GRID_ROWS = 5
_MAX_GRID_WIDTH = 8


class ShapePropertiesParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["solids", "grid", "mixed"] = "mixed"
    solids: tuple[SolidShape, ...] = SOLID_SHAPES
    solid_properties: tuple[SolidProperty, ...] = SOLID_PROPERTIES
    grid_properties: tuple[GridProperty, ...] = GRID_PROPERTIES
    grids: tuple[tuple[str, ...], ...] = Field(default=GRID_SEEDS)

    @model_validator(mode="after")
    def _check_bounds(self) -> ShapePropertiesParams:
        if self.mode in ("solids", "mixed") and (not self.solids or not self.solid_properties):
            raise ValueError("Solids mode requires non-empty solids and solid_properties.")
        if self.mode in ("grid", "mixed"):
            if not self.grid_properties or not self.grids:
                raise ValueError("Grid mode requires non-empty grids and grid_properties.")
            for rows in self.grids:
                validate_grid_rows(rows)
        return self


def solid_property_count(shape: str, prop: str) -> int:
    """Derive faces, vertices, or edges from prism/pyramid topology."""
    if shape not in _SOLID_TOPOLOGY or prop not in SOLID_PROPERTIES:
        raise ValueError(f"Unsupported solid/property: {shape!r}, {prop!r}.")
    topology, base_sides = _SOLID_TOPOLOGY[shape]
    if topology == "prism":
        return {"faces": base_sides + 2, "vertices": 2 * base_sides, "edges": 3 * base_sides}[prop]
    return {"faces": base_sides + 1, "vertices": base_sides + 1, "edges": 2 * base_sides}[prop]


def validate_grid_rows(rows: Sequence[str]) -> frozenset[tuple[int, int]]:
    """Validate tight, rectangular, binary, four-neighbour connected grid rows and return occupied cell coords."""
    if not 1 <= len(rows) <= _MAX_GRID_ROWS:
        raise ValueError(f"Grid needs 1 to {_MAX_GRID_ROWS} rows.")
    width = len(rows[0])
    if not 1 <= width <= _MAX_GRID_WIDTH:
        raise ValueError(f"Grid needs 1 to {_MAX_GRID_WIDTH} columns.")
    if any(len(row) != width for row in rows):
        raise ValueError("Grid rows must have equal width.")
    if any(set(row) - {"0", "1"} for row in rows):
        raise ValueError("Grid rows may contain only '0' and '1'.")
    if any("1" not in row for row in rows):
        raise ValueError("Grid rows must not contain empty padding rows.")
    if not any(row[0] == "1" for row in rows) or not any(row[-1] == "1" for row in rows):
        raise ValueError("Grid must not contain empty outer columns.")
    cells = {(r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "1"}
    remaining = set(cells)
    stack = [remaining.pop()]
    while stack:
        r, c = stack.pop()
        for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if nb in remaining:
                remaining.remove(nb)
                stack.append(nb)
    if remaining:
        raise ValueError("Occupied grid cells must be four-neighbour connected.")
    return frozenset(cells)


def grid_property_count(rows: Sequence[str], prop: str) -> int:
    """Compute area (occupied cells) or perimeter (exposed unit edges) for a valid unit-grid shape."""
    if prop not in GRID_PROPERTIES:
        raise ValueError(f"Unsupported grid property: {prop!r}.")
    cells = validate_grid_rows(rows)
    if prop == "area":
        return len(cells)
    return sum(1 for r, c in cells for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if nb not in cells)


def check_shape_property(shape: str, prop: str, rows: Sequence[str], value: object) -> Verdict:
    """Check one exact integer shape property count (strict int; bools and strings rejected)."""
    if not is_strict_int(value):
        return Verdict(False, 0.0, "invalid_value")
    if shape == GRID_SHAPE:
        expected = grid_property_count(rows, prop)
        if value == expected:
            return Verdict(True, 1.0)
        other_prop = "area" if prop == "perimeter" else "perimeter"
        if value == grid_property_count(rows, other_prop):
            return Verdict(False, 0.0, "confused_area_and_perimeter")
        height = len(rows)
        width = len(rows[0])
        if prop == "perimeter" and value == 2 * (height + width):
            return Verdict(False, 0.0, "bounding_box_perimeter")
        if prop == "area" and value == height * width:
            return Verdict(False, 0.0, "bounding_box_area")
        return Verdict(False, 0.0, "wrong_count")
    expected = solid_property_count(shape, prop)
    if value == expected:
        return Verdict(True, 1.0)
    for other_prop in SOLID_PROPERTIES:
        if other_prop != prop and value == solid_property_count(shape, other_prop):
            return Verdict(False, 0.0, f"confused_with_{other_prop}")
    return Verdict(False, 0.0, "wrong_count")


_PLACEHOLDERS = frozenset({"shape", "property"})


class ShapePropertiesGenerator:
    """Native generator for `strata.maths.shape_properties@1`."""

    ref = "strata.maths.shape_properties"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ShapePropertiesParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return _PLACEHOLDERS

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        p = cast("ShapePropertiesParams", params)
        use_grid = p.mode == "grid" or (p.mode == "mixed" and rng.randrange(2) == 1)
        if use_grid:
            shape = GRID_SHAPE
            rows = list(rng.choice(p.grids))
            prop: str = rng.choice(p.grid_properties)
            expected = grid_property_count(rows, prop)
            default_prompt = (
                "Find the perimeter in grid units." if prop == "perimeter" else "Find the area in square grid units."
            )
        else:
            shape = rng.choice(p.solids)
            rows = []
            prop = rng.choice(p.solid_properties)
            expected = solid_property_count(shape, prop)
            default_prompt = "How many {property} does the {shape} have?"
        fmt = {"shape": shape.replace("-", " "), "property": prop}
        prompt = format_text(wording.prompt, default_prompt, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=str(expected),
            stimulus={
                "kind": "shape_properties",
                "shape": shape,
                "property": prop,
                "rows": rows,
            },
            key={
                "shape": shape,
                "property": prop,
                "rows": rows,
                "expected": expected,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_shape_property(
            str(key["shape"]),
            str(key["property"]),
            cast("Sequence[str]", key["rows"]),
            response.get("value"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        shape = str(key["shape"])
        prop = str(key["property"])
        rows = list(cast("Sequence[str]", key["rows"]))
        expected = int(key["expected"])
        traps: list[TrapResponse] = []
        if shape == GRID_SHAPE:
            other_prop = "area" if prop == "perimeter" else "perimeter"
            other_val = grid_property_count(rows, other_prop)
            if other_val != expected:
                traps.append(TrapResponse(response={"value": other_val}, misconception="confused_area_and_perimeter"))
            bbox = 2 * (len(rows) + len(rows[0])) if prop == "perimeter" else len(rows) * len(rows[0])
            if bbox != expected and bbox != other_val:
                code = "bounding_box_perimeter" if prop == "perimeter" else "bounding_box_area"
                traps.append(TrapResponse(response={"value": bbox}, misconception=code))
            if not traps:
                traps.append(TrapResponse(response={"value": expected + 1}, misconception="wrong_count"))
        else:
            alt = next(
                (op for op in SOLID_PROPERTIES if op != prop and solid_property_count(shape, op) != expected),
                None,
            )
            if alt is not None:
                traps.append(
                    TrapResponse(
                        response={"value": solid_property_count(shape, alt)},
                        misconception=f"confused_with_{alt}",
                    )
                )
        return SampleResponses(
            valid=({"value": expected},),
            invalid=({"value": True}, {"value": str(expected)}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        shape = str(key["shape"])
        prop = str(key["property"])
        rows = list(cast("Sequence[str]", key["rows"]))
        expected = int(key["expected"])
        recomputed = grid_property_count(rows, prop) if shape == GRID_SHAPE else solid_property_count(shape, prop)
        if expected != recomputed:
            issues.append(f"Stored expected {expected} does not match recomputed {recomputed}.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected count.")
        return issues
