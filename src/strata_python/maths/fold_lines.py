"""Reusable lines-of-symmetry generator and `Verdict` checker (`strata.maths.fold_lines@1`).

Matches the `fold-lines` exercise family: require every distinct reflection axis modulo 180 degrees (clockwise from
vertical in whole degrees) for upright centred shapes, with each fold's two halves coloured red and blue."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, model_validator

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
    "SYMMETRY_STEPS",
    "FoldLinesGenerator",
    "FoldLinesParams",
    "check_fold_lines",
    "expected_fold_angles",
]

SymmetryShape = Literal["square", "equilateral-triangle", "five-petal-flower", "non-square-rectangle"]

# Angular step (degrees clockwise from vertical, modulo 180) between reflection axes of each upright shape.
SYMMETRY_STEPS: dict[SymmetryShape, int] = {
    "square": 45,
    "equilateral-triangle": 60,
    "five-petal-flower": 36,
    "non-square-rectangle": 90,
}


def expected_fold_angles(shape: str) -> tuple[int, ...]:
    """Return canonical reflection axes in `[0, 180)` degrees clockwise from vertical."""
    if shape not in SYMMETRY_STEPS:
        raise ValueError(f"Unsupported symmetry shape: {shape!r}.")
    step = SYMMETRY_STEPS[shape]
    return tuple(range(0, 180, step))


class FoldLinesParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    shapes: tuple[SymmetryShape, ...] = (
        "square",
        "equilateral-triangle",
        "five-petal-flower",
        "non-square-rectangle",
    )
    require_halves_colours: bool = True

    @model_validator(mode="after")
    def _check_bounds(self) -> FoldLinesParams:
        if not self.shapes:
            raise ValueError("shapes must not be empty.")
        return self


def check_fold_lines(shape: str, folds: object, *, require_halves_colours: bool = True) -> Verdict:
    """Check submitted fold lines (angles modulo 180° and optional red/blue half colours)."""
    expected = set(expected_fold_angles(shape))
    if not isinstance(folds, Sequence) or isinstance(folds, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    seq = cast("Sequence[object]", folds)
    if not seq:
        return Verdict(False, 0.0, "wrong_count")
    axes: set[int] = set()
    has_dup = False
    for entry in seq:
        if not isinstance(entry, Mapping):
            return Verdict(False, 0.0, "invalid_value")
        item = cast("Mapping[str, Any]", entry)
        angle = item.get("angle")
        if not is_strict_int(angle):
            return Verdict(False, 0.0, "invalid_value")
        if require_halves_colours:
            colours = item.get("colours")
            if not isinstance(colours, (list, tuple)) or list(cast("Sequence[object]", colours)) not in (
                ["red", "blue"],
                ["blue", "red"],
            ):
                return Verdict(False, 0.0, "invalid_colours")
        norm = angle % 180
        if norm in axes:
            has_dup = True
        axes.add(norm)
    if has_dup:
        score = len(axes & expected) / len(expected)
        return Verdict(False, score, "duplicate_axis")
    if len(seq) != len(expected):
        score = len(axes & expected) / max(len(expected), len(axes))
        return Verdict(False, score, "wrong_count")
    if axes != expected:
        score = len(axes & expected) / len(expected)
        return Verdict(False, score, "invalid_axis")
    return Verdict(True, 1.0)


_PLACEHOLDERS = frozenset({"shape", "copies"})


class FoldLinesGenerator:
    """Native generator for `strata.maths.fold_lines@1`."""

    ref = "strata.maths.fold_lines"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return FoldLinesParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"trace_draw", "encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return _PLACEHOLDERS

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        del data, step
        p = cast("FoldLinesParams", params)
        return len(set(p.shapes))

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
        p = cast("FoldLinesParams", params)
        shape = rng.choice(p.shapes)
        angles = expected_fold_angles(shape)
        copies = len(angles)
        fmt = {"shape": shape.replace("-", " "), "copies": copies}
        default_prompt = (
            "Draw a different line of symmetry on each copy of the {shape} and colour one half red and the other blue."
            if p.require_halves_colours
            else "Draw a different line of symmetry on each copy of the {shape}."
        )
        prompt = format_text(wording.prompt, default_prompt, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(a) for a in angles),
            stimulus={
                "kind": "fold_lines",
                "shape": shape,
                "copies": copies,
                "require_halves_colours": p.require_halves_colours,
            },
            key={
                "shape": shape,
                "angles": list(angles),
                "require_halves_colours": p.require_halves_colours,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_fold_lines(
            str(key["shape"]),
            response.get("folds"),
            require_halves_colours=bool(key.get("require_halves_colours", True)),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        angles = list(cast("Sequence[int]", key["angles"]))
        need_colours = bool(key.get("require_halves_colours", True))
        valid_folds = (
            [{"angle": a, "colours": ["red", "blue"]} for a in angles]
            if need_colours
            else [{"angle": a} for a in angles]
        )
        valid: list[dict[str, Any]] = [{"folds": valid_folds}]
        if need_colours:
            valid.append({"folds": [{"angle": a, "colours": ["blue", "red"]} for a in reversed(angles)]})
        else:
            valid.append({"folds": [{"angle": a + 180} for a in reversed(angles)]})
        dup_folds = [
            dict(valid_folds[0]),
            {"angle": angles[0] + 180, **({} if not need_colours else {"colours": ["red", "blue"]})},
            *valid_folds[2:],
        ]
        bad_axis = list(valid_folds)
        bad_axis[-1] = {**bad_axis[-1], "angle": (angles[-1] + 15) % 180}
        traps: list[TrapResponse] = [
            TrapResponse(response={"folds": dup_folds}, misconception="duplicate_axis"),
            TrapResponse(response={"folds": valid_folds[:-1]}, misconception="wrong_count"),
            TrapResponse(response={"folds": bad_axis}, misconception="invalid_axis"),
        ]
        if need_colours:
            bad_col = list(valid_folds)
            bad_col[0] = {"angle": angles[0], "colours": ["red", "red"]}
            traps.append(TrapResponse(response={"folds": bad_col}, misconception="invalid_colours"))
        return SampleResponses(
            valid=tuple(valid),
            invalid=({"folds": "bad"}, {"folds": [{"angle": True, "colours": ["red", "blue"]}]}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        shape = str(key["shape"])
        angles = list(cast("Sequence[int]", key["angles"]))
        if tuple(angles) != expected_fold_angles(shape):
            issues.append(f"Stored angles {angles} do not match symmetry axes for {shape!r}.")
        if "angles" in built.stimulus:
            issues.append("Stimulus must not leak symmetry angles.")
        return issues
