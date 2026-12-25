"""Reusable fraction shading generator and `Verdict` checker (`strata.maths.fraction_shading@1`).

Matches the `fraction-shading` exercise family and `strata-react`'s `FractionShape`: accept any distinct in-range cell
selection whose count equals `numerator / denominator` of the total equal-area cells, rejecting duplicates across
multiple requested arrangements."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, parse_int_list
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

__all__ = ["FractionShadingGenerator", "FractionShadingParams", "check_fraction_shading"]


class FractionShadingParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    denominators: tuple[int, ...] = (2, 4)
    subdivide_max: int = Field(default=1, ge=1, le=3)
    arrangements: int = Field(default=1, ge=1, le=3)

    @model_validator(mode="after")
    def _check_bounds(self) -> FractionShadingParams:
        if not self.denominators or any(d < 2 or d > 12 for d in self.denominators):
            raise ValueError("denominators must be non-empty integers between 2 and 12.")
        return self


def check_fraction_shading(
    cells: int,
    numerator: int,
    denominator: int,
    arrangements: int,
    selections: object,
) -> Verdict:
    """Check one or more distinct selections of cell indices matching `numerator / denominator`."""
    if not isinstance(selections, Sequence) or isinstance(selections, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    sels = cast("Sequence[object]", selections)
    if len(sels) != arrangements:
        return Verdict(False, 0.0, "wrong_count")
    seen: set[frozenset[int]] = set()
    good = 0
    for sel_raw in sels:
        sel = parse_int_list(sel_raw)
        if sel is None:
            return Verdict(False, good / arrangements, "invalid_value")
        if any(idx < 0 or idx >= cells for idx in sel):
            return Verdict(False, good / arrangements, "out_of_range")
        if len(set(sel)) != len(sel):
            return Verdict(False, good / arrangements, "duplicate_cell")
        key = frozenset(sel)
        if key in seen:
            return Verdict(False, good / arrangements, "duplicate_arrangement")
        seen.add(key)
        if len(sel) * denominator == numerator * cells:
            good += 1
        elif len(sel) == numerator and cells != denominator:
            return Verdict(False, good / arrangements, "wrong_proportion")
        else:
            return Verdict(False, good / arrangements, "wrong_count")
    return Verdict(True, 1.0)


_ONES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
_PARTS = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
          10: "tenth", 12: "twelfth"}  # fmt: skip


def _fraction_words(numerator: int, denominator: int) -> str:
    """ "three quarters"; empty for parts with no everyday name."""
    part = _PARTS.get(denominator)
    if part is None or not 1 <= numerator <= len(_ONES):
        return ""
    many = "halves" if part == "half" else f"{part}s"
    return f"{_ONES[numerator - 1]} {part if numerator == 1 else many}"


_PLACEHOLDERS = frozenset({"numerator", "denominator", "cells", "arrangements"})


class FractionShadingGenerator:
    """Native generator for `strata.maths.fraction_shading@1`."""

    ref = "strata.maths.fraction_shading"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return FractionShadingParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"select_match", "encode_compose"})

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
        p = cast("FractionShadingParams", params)
        den = rng.choice(p.denominators)
        num = rng.randint(1, den - 1)
        scale = rng.randint(1, p.subdivide_max)
        while math.comb(den * scale, num * scale) < p.arrangements:
            scale += 1
        cells = den * scale
        target = num * scale
        values = {
            "numerator": num,
            "denominator": den,
            "cells": cells,
            "arrangements": p.arrangements,
        }
        default_prompt = (
            "Shade {numerator}/{denominator} of the shape."
            if p.arrangements == 1
            else "Shade {numerator}/{denominator} in {arrangements} different ways."
        )
        prompt = format_text(wording.prompt, default_prompt, values)
        # "3/4" read aloud is not "three quarters", so the generator's own line is spoken in words.
        spoken = prompt
        if not wording.prompt and (words := _fraction_words(num, den)):
            spoken = prompt.replace(f"{num}/{den}", words)
        say = format_text(wording.say, spoken, values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=f"{num}/{den}",
            stimulus={
                "kind": "fraction_shading",
                "cells": cells,
                "numerator": num,
                "denominator": den,
                "arrangements": p.arrangements,
            },
            key={
                "cells": cells,
                "numerator": num,
                "denominator": den,
                "arrangements": p.arrangements,
                "target_cells": target,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        raw_selections = response.get("selections")
        if raw_selections is None and int(key["arrangements"]) == 1 and "cells" in response:
            raw_selections = [response["cells"]]
        return check_fraction_shading(
            int(key["cells"]),
            int(key["numerator"]),
            int(key["denominator"]),
            int(key["arrangements"]),
            raw_selections,
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        cells = int(key["cells"])
        num = int(key["numerator"])
        den = int(key["denominator"])
        arr = int(key["arrangements"])
        target = int(key["target_cells"])
        valid_sels = [list(combo) for combo in itertools.islice(itertools.combinations(range(cells), target), arr)]
        traps: list[TrapResponse] = [
            TrapResponse(response={"selections": [[-1] * target, *valid_sels[1:]]}, misconception="out_of_range"),
        ]
        if target >= 2:
            traps.append(
                TrapResponse(
                    response={"selections": [[0, 0, *range(2, target)], *valid_sels[1:]]},
                    misconception="duplicate_cell",
                )
            )
        if arr > 1:
            traps.append(
                TrapResponse(
                    response={"selections": [valid_sels[0]] * arr},
                    misconception="duplicate_arrangement",
                )
            )
        if cells != den:
            traps.append(
                TrapResponse(
                    response={"selections": [list(range(num)), *valid_sels[1:]]},
                    misconception="wrong_proportion",
                )
            )
        return SampleResponses(
            valid=({"selections": valid_sels},),
            invalid=({"selections": []}, {"selections": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        cells = int(key["cells"])
        den = int(key["denominator"])
        target = int(key["target_cells"])
        arr = int(key["arrangements"])
        if cells % den != 0:
            issues.append(f"cells ({cells}) must be divisible by denominator ({den}).")
        if math.comb(cells, target) < arr:
            issues.append(f"Not enough distinct arrangements ({math.comb(cells, target)} < {arr}).")
        if "target_cells" in built.stimulus:
            issues.append("Stimulus must not leak target cell count.")
        return issues
