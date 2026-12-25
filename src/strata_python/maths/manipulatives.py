"""Counters, sticks and cards generator (`strata.maths.manipulatives@1`) over `strata_python.manipulatives`.

    params = ManipulativesParams(variant="top_up")             # or "open", "share", "sticks"
    ManipulativesParams(variant="authored", spec={...}, witness={...})   # an authored board
    ManipulativesParams(variant="clock", clock={"target": {"hour": 9}})   # hands to set, see `strata_python.clock`
    ManipulativesParams(variant="rods", rods={...})       # build a shape with sticks (`strata_python.building`)
    ManipulativesParams(variant="cubes", cubes={...})     # build or count unit cubes

Every generated board is built from a witness (a state that passes), so it is solvable by construction; `verify_round`
checks the witness. Matchstick puzzles are picked from the authored list below (each one is a false statement that one
stick move makes true), never invented at random.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, model_validator

from strata_python import clock as clocks
from strata_python.building import (
    CubeBuild,
    RodBuild,
    cube_stimulus,
    example_cubes,
    example_rods,
    grade_cubes,
    grade_rods,
    rod_stimulus,
)
from strata_python.exercises import Verdict
from strata_python.manipulatives import ManipulativesSpec, State, Sticks, grade, initial_state, solve, stimulus
from strata_python.maths._common import format_text
from strata_python.maths._picture_family import literal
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
    "PUZZLES",
    "ManipulativesGenerator",
    "ManipulativesParams",
    "matchstick_board",
]

Variant = Literal["top_up", "open", "share", "sticks", "authored", "clock", "rods", "cubes"]

# Object art strata-react draws for scenes, so each round varies what is counted.
_KINDS = ("apple", "ball", "block", "duck", "egg", "fish", "flower", "leaf", "star", "sweet")

# Symbols as matchsticks in a 40 by 60 cell: each symbol is a set of named segments.
_SEGMENTS: dict[str, tuple[float, float, float, float]] = {
    "v": (20, 0, 20, 60),
    "vl": (4, 0, 20, 60),
    "vr": (36, 0, 20, 60),
    "x1": (6, 0, 34, 60),
    "x2": (34, 0, 6, 60),
    "h": (4, 30, 36, 30),
    "p": (20, 14, 20, 46),
    "e1": (4, 20, 36, 20),
    "e2": (4, 40, 36, 40),
}
_NUMERAL = {"I": ("v",), "V": ("vl", "vr"), "X": ("x1", "x2")}
_OPERATOR = {"-": ("h",), "+": ("h", "p"), "=": ("e1", "e2")}

# (shown, one solution); "." is an empty numeral position a stick can move into.
PUZZLES: tuple[tuple[str, str], ...] = (
    ("VI+I=V.", "V.+I=VI"),
    ("III+I=II.", "II.+I=III"),
    ("II-I=IIII", "II+I=III."),
    ("V+.I=III", "V-II=III"),
    ("X-I=XII", "X+I=XI."),
)


def matchstick_board(shown: str, moves: int = 1) -> ManipulativesSpec:
    """A stick board for a written statement over I, V, X, +, -, = and '.' (an empty numeral position), solved by moving exactly `moves` sticks."""
    slots: list[dict[str, Any]] = []
    preset: list[str] = []
    groups: list[dict[str, list[str]]] = []
    for i, symbol in enumerate(shown):
        table = _OPERATOR if symbol in "+-=" else _NUMERAL
        names = dict.fromkeys(n for segments in table.values() for n in segments)
        for name in names:
            x1, y1, x2, y2 = _SEGMENTS[name]
            slots.append({"id": f"p{i}-{name}", "x1": i * 48 + x1, "y1": y1, "x2": i * 48 + x2, "y2": y2})
        groups.append({s: [f"p{i}-{n}" for n in segments] for s, segments in table.items()})
        if symbol != ".":
            preset += [f"p{i}-{n}" for n in table[symbol]]
    return ManipulativesSpec.model_validate(
        {
            "sticks": {"slots": slots, "preset": preset, "glyph_groups": groups},
            "rules": [{"moves": {"eq": moves}}],
        }
    )


class ManipulativesParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Variant = "top_up"
    spec: dict[str, Any] | None = None
    witness: dict[str, Any] | None = None
    clock: clocks.ClockSpec | None = None  # variant "clock"; a random whole hour when left out
    rods: RodBuild | None = None
    cubes: CubeBuild | None = None

    @model_validator(mode="after")
    def _check(self) -> ManipulativesParams:
        if self.clock is not None and self.variant != "clock":
            raise ValueError("clock is only for variant='clock'.")
        if (self.rods is not None) != (self.variant == "rods") or (self.cubes is not None) != (self.variant == "cubes"):
            raise ValueError("variant='rods' takes rods and variant='cubes' takes cubes, and no other variant does.")
        if self.variant != "authored":
            if self.spec is not None or self.witness is not None:
                raise ValueError("spec and witness are only for variant='authored'.")
            return self
        if self.spec is None:
            raise ValueError("an authored board needs a spec.")
        spec = ManipulativesSpec.model_validate(self.spec)
        if self.witness is not None:
            if not grade(spec, self.witness).verdict.correct:
                raise ValueError("the witness does not pass the spec.")
        elif spec.sticks is not None or solve(spec) is None:
            raise ValueError("no witness given and none found by trying counts: the board may be unsolvable.")
        return self


_CUBE_PROMPTS = {
    "copy": "Build the same shape with cubes.",
    "count": "How many cubes are there?",
    "from_top_view": "Each number says how many cubes are stacked there. Build it.",
}


def _build_of(key: Mapping[str, Any]) -> RodBuild | CubeBuild | None:
    if "rods" in key:
        return RodBuild.model_validate(key["rods"])
    return CubeBuild.model_validate(key["cubes"]) if "cubes" in key else None


def _grade_build(build: RodBuild | CubeBuild, response: Mapping[str, Any]) -> Verdict:
    return grade_rods(build, response) if isinstance(build, RodBuild) else grade_cubes(build, response)


def _example_build(build: RodBuild | CubeBuild) -> dict[str, Any]:
    return example_rods(build) if isinstance(build, RodBuild) else example_cubes(build)


def _build_round(build: RodBuild | CubeBuild, wording: Wording) -> BuiltRound:
    if isinstance(build, RodBuild):
        default = "Make the same shape with sticks." if build.show_model else "Make the shape with sticks."
        shown, key = rod_stimulus(build), {"rods": build.model_dump(mode="json")}
    else:
        default = _CUBE_PROMPTS.get(build.task) or f"Build a shape with {build.total} cubes."
        shown, key = cube_stimulus(build), {"cubes": build.model_dump(mode="json")}
    prompt = format_text(wording.prompt, literal(default), {})
    return BuiltRound(
        prompt=prompt, say=format_text(wording.say, literal(prompt), {}), answer=None, stimulus=shown, key=key
    )


def _witness_of(state_zones: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    return {"zones": {z: dict(v) for z, v in state_zones.items()}}


def _generate(variant: str, rng: random.Random) -> tuple[ManipulativesSpec, dict[str, Any], str]:
    """One random board, a passing state for it and its prompt."""
    kind = rng.choice(_KINDS)
    items = [{"kind": kind, "supply": 30}]
    if variant == "sticks":
        shown, solved = rng.choice(PUZZLES)
        board = matchstick_board(shown)
        answer = matchstick_board(solved).sticks
        return board, {"sticks": list(cast("Sticks", answer).preset)}, "Move one stick to make this true."
    if variant == "top_up":
        given = rng.randint(1, 10)
        target = given + rng.randint(1, 20)
        spec = {
            "items": items,
            "zones": [{"id": "z", "preset": {kind: given}, "capacity": 30}],
            "rules": [{"count": {"zone": "z", "eq": target}}],
        }
        return (
            ManipulativesSpec.model_validate(spec),
            {"zones": {"z": {kind: target}}},
            f"Make {target} in the box. There {'is' if given == 1 else 'are'} {given} already.",
        )
    zones = [{"id": "a", "label": "Box A"}, {"id": "b", "label": "Box B"}]
    if variant == "open":
        a, extra = rng.randint(1, 8), rng.randint(1, 5)
        more = rng.random() < 0.5
        b = a + extra if more else a
        spec = {
            "items": items,
            "zones": zones,
            "rules": [
                {"count": {"zone": "a", "eq": a}},
                {"relation": {"a": "b", "op": ">" if more else "=", "b": "a"}},
            ],
        }
        words = "more than" if more else "the same number as"
        return (
            ManipulativesSpec.model_validate(spec),
            {"zones": {"a": {kind: a}, "b": {kind: b}}},
            f"Put {a} in Box A. Put {words} Box A in Box B.",
        )
    # Two boxes or three, with one rule about them.
    count = rng.choice((2, 3))
    zones = [{"id": i, "label": f"Box {i.upper()}"} for i in "abc"[:count]]
    rule = rng.choice(("same", "more", "odd"))
    if rule == "same":
        each = rng.randint(3, 20 // count)
        total = count * each
        parts = [each] * count
        extra = [{"relation": {"a": "a", "op": "=", "b": z["id"]}} for z in zones[1:]]
        words = "Put the same number in each box."
    else:
        total = rng.randint(6, 20)
        if rule == "more":
            first = rng.randint(total // 2 + 1, total - 1)
            extra = [{"relation": {"a": "a", "op": ">", "b": z["id"]}} for z in zones[1:]]
            words = "Put more in Box A than in " + ("each other box." if count == 3 else "Box B.")
        else:
            first = rng.randrange(1, total, 2)
            extra = [{"parity": {"zone": "a", "is": "odd"}}]
            words = "Put an odd number in Box A."
        rest = total - first
        parts = [first, rest] if count == 2 else [first, rest // 2, rest - rest // 2]
    ids = [z["id"] for z in zones]
    spec = {
        "items": [{"kind": kind, "supply": total}],
        "zones": zones,
        "rules": [{"total": {"zones": ids, "value": total}}, *extra],
    }
    return (
        ManipulativesSpec.model_validate(spec),
        {"zones": {i: {kind: n} if n else {} for i, n in zip(ids, parts, strict=True)}},
        f"Share {total} between the {'two' if count == 2 else 'three'} boxes. {words}",
    )


def _clock_round(spec: clocks.ClockSpec | None, wording: Wording, rng: random.Random) -> BuiltRound:
    if spec is None:
        hour = rng.randint(1, 11)  # never 12, where the clock starts
        spec = clocks.ClockSpec.model_validate(
            {"target": {"hour": hour}, "prompt": f"Set the clock to {hour} o'clock."}
        )
    prompt = format_text(wording.prompt, literal(spec.prompt), {})
    return BuiltRound(
        prompt=prompt,
        say=format_text(wording.say, literal(prompt), {}),
        answer=None,
        stimulus=clocks.stimulus(spec),
        key={"clock": spec.model_dump(mode="json")},
    )


def _clock_samples(spec: clocks.ClockSpec) -> SampleResponses:
    later = spec.target.hour % 12 + 1
    wrong = {"hour": later, "minute": spec.target.minute, "events": [{"type": "set"}]}
    return SampleResponses(
        valid=(clocks.example_response(spec),),
        invalid=({}, {"hour": "9", "minute": 0}, {"hour": later, "minute": 7}),
        traps=(TrapResponse(response=wrong, misconception="wrong_hour"),),
    )


class ManipulativesGenerator:
    """Native generator for `strata.maths.manipulatives@1`."""

    ref = "strata.maths.manipulatives"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ManipulativesParams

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
        return frozenset()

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
        p = cast("ManipulativesParams", params)
        if p.variant == "clock":
            return _clock_round(p.clock, wording, rng)
        build = p.rods or p.cubes
        if build is not None:
            return _build_round(build, wording)
        if p.variant == "authored":
            spec = ManipulativesSpec.model_validate(p.spec)
            witness = p.witness
            if witness is None:
                found = cast("State", solve(spec))  # ParamsModel already proved there is one
                witness = _witness_of(found.zones)
            default = "Put things in the right places."
        else:
            spec, witness, default = _generate(p.variant, rng)
        prompt = format_text(wording.prompt, literal(default), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=None,
            stimulus=stimulus(spec),
            key={"spec": spec.model_dump(mode="json"), "witness": witness},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        if "clock" in key:
            return clocks.grade(clocks.ClockSpec.model_validate(key["clock"]), response)
        build = _build_of(key)
        if build is not None:
            return _grade_build(build, response)
        return grade(ManipulativesSpec.model_validate(key["spec"]), response).verdict

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        if "clock" in key:
            return _clock_samples(clocks.ClockSpec.model_validate(key["clock"]))
        build = _build_of(key)
        if build is not None:
            return SampleResponses(
                valid=(_example_build(build),),
                invalid=(
                    {"sticks": "x", "heights": "x", "total": "x"},
                    {"sticks": [3], "heights": [[9]], "total": 1.5},
                ),
            )
        spec = ManipulativesSpec.model_validate(key["spec"])
        good = cast("dict[str, Any]", key["witness"])
        start = initial_state(spec)
        nothing: dict[str, Any] = {"zones": _witness_of(start.zones)["zones"], "sticks": start.sticks}
        traps: list[TrapResponse] = []
        # Leaving the board as it was shown is the commonest way to be wrong.
        reason = grade(spec, nothing).verdict.reason
        if reason is not None:
            traps.append(TrapResponse(response=nothing, misconception=reason))
        return SampleResponses(
            valid=(good,),
            invalid=({"zones": "bad"}, {"sticks": [3]}, {"zones": {"nowhere": {}}}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        if "clock" in key:
            face = clocks.ClockSpec.model_validate(key["clock"])
            if not clocks.grade(face, clocks.example_response(face)).correct:
                issues.append("The example setting does not pass.")
            if "target" in built.stimulus:
                issues.append("Stimulus must not leak the target.")
            return issues
        build = _build_of(key)
        if build is not None:
            if not _grade_build(build, _example_build(build)).correct:
                issues.append("The example build is not accepted.")
            # By field name, not by text: an author may well call a box "answer".
            boxes = cast("list[dict[str, Any]]", built.stimulus.get("boxes", []))
            if {"goal", "answer", "counts", "heights"} & set(built.stimulus) or any("answer" in b for b in boxes):
                issues.append("Stimulus must not leak the answer.")
            return issues
        spec = ManipulativesSpec.model_validate(key["spec"])
        if not grade(spec, cast("dict[str, Any]", key["witness"])).verdict.correct:
            issues.append("The witness state does not pass the rules.")
        if {"rules", "witness", "glyph_groups"} & set(built.stimulus) or "glyph_groups" in str(built.stimulus):
            issues.append("Stimulus must not leak the rules.")
        return issues
