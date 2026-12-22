"""Number line marking generator and `Verdict` checker (`strata.maths.number_line_marking@1`).

Mark, label, colour, hop along and join to points on whole-number lines (learning-research spec
`family-number-line-marking`). The caller supplies the values (what a picture or a sum is worth is not worked out here);
this module only checks what was tapped. Every `items` list follows the lines (`mark`, `label`, `colour`, `jumps`) or
the cards (`join-point`, `join-line`), so a board can keep what is right and clear the rest. No pixel tolerance: the
board snaps to a tick before it records."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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

__all__ = [
    "JumpSpec",
    "LineGrade",
    "LineSpec",
    "NumberLineMarkingGenerator",
    "NumberLineMarkingParams",
    "example_response",
    "grade_number_line",
    "jump_chain",
]

Task = Literal["mark", "label", "colour", "join-point", "join-line", "jumps", "show"]
Shape = Literal["straight", "vertical", "zigzag", "spiral"]

_MAX_TICKS = 31
_MAX_ITEMS = 200  # bound on any list in a response, so a hostile one cannot cost much


class LineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str | None = None
    start: int = Field(ge=0, le=30)
    end: int = Field(ge=0, le=30)
    step: int = Field(default=1, ge=1)
    shape: Shape = "straight"
    labels: tuple[int, ...] = ()
    dots: tuple[int, ...] = ()
    targets: tuple[int, ...] = ()
    optional: tuple[int, ...] = ()
    max_marks: int | None = Field(default=None, ge=1, le=31)
    spare: bool = False  # one extra label box past the end, which may stay blank or hold the next number

    @property
    def ticks(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.end + 1, self.step))

    @model_validator(mode="after")
    def _check(self) -> LineSpec:
        if not self.start < self.end:
            raise ValueError(f"line start ({self.start}) must be below end ({self.end}).")
        if (self.end - self.start) % self.step:
            raise ValueError(f"step {self.step} does not divide {self.end - self.start}.")
        if len(self.ticks) > _MAX_TICKS:
            raise ValueError(f"a line has at most {_MAX_TICKS} ticks.")
        ticks = set(self.ticks)
        for name in ("labels", "dots", "targets", "optional"):
            off = [v for v in getattr(self, name) if v not in ticks]
            if off:
                raise ValueError(f"{name} {off} are not on the line.")
        return self


class JumpSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    start: int = Field(alias="from", serialization_alias="from")
    size: int
    count: int | Literal["to-end"]

    @model_validator(mode="after")
    def _check(self) -> JumpSpec:
        if self.size == 0:
            raise ValueError("a jump size must not be 0.")
        if isinstance(self.count, int) and not 1 <= self.count <= 10:
            raise ValueError("jump count must be 1 to 10 or 'to-end'.")
        return self


class CardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=80)
    value: int | None = None
    line: str | None = None
    pupil: bool = False  # join-point: the value is the pupil's own typed result (p043/q01)


def jump_chain(line: LineSpec, jump: JumpSpec) -> list[tuple[int, int]]:
    """The hops `[from, to]` of `jump` on `line`; `to-end` stops at the last landing inside the line."""
    ticks = set(line.ticks)
    if jump.start not in ticks:
        raise ValueError(f"a jump starts at {jump.start}, which is not on the line.")
    out: list[tuple[int, int]] = []
    here = jump.start
    count = _MAX_TICKS if jump.count == "to-end" else jump.count
    for _ in range(count):
        there = here + jump.size
        if there not in ticks:
            if jump.count == "to-end" and (there < line.start or there > line.end):
                break
            raise ValueError(f"a jump lands at {there}, which is not on the line.")
        out.append((here, there))
        here = there
    if not out:
        raise ValueError("a jump makes no hop inside the line.")
    return out


class NumberLineMarkingParams(BaseModel):
    """Authored lines, or none of them and a seeded random question (`task` picks which kind)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task | None = None
    lines: tuple[LineSpec, ...] = Field(default=(), max_length=6)
    colours: dict[str, tuple[int, ...]] = Field(default_factory=dict)
    palette: tuple[str, ...] = ()
    jumps: tuple[JumpSpec, ...] = ()
    cards: tuple[CardSpec, ...] = Field(default=(), max_length=20)
    instruction: str | None = None

    def line_id(self, i: int) -> str:
        return self.lines[i].id or f"L{i + 1}"

    @model_validator(mode="after")
    def _check(self) -> NumberLineMarkingParams:
        if not self.lines:
            if self.colours or self.cards or self.jumps or self.palette:
                raise ValueError("colours, cards, jumps and palette need lines.")
            if self.task in ("join-line", "show"):
                raise ValueError(f"task {self.task} must be authored with lines.")
            return self
        if self.task is None:
            raise ValueError("task is required when lines are given.")
        ids = [self.line_id(i) for i in range(len(self.lines))]
        if len(set(ids)) != len(ids):
            raise ValueError("line ids must be different.")
        if len({c.id for c in self.cards}) != len(self.cards):
            raise ValueError("card ids must be different.")
        all_ticks = {t for line in self.lines for t in line.ticks}
        if self.task == "mark":
            if not any(line.targets for line in self.lines):
                raise ValueError("mark needs targets.")
            for line in self.lines:
                wanted = len(set(line.targets))
                if line.max_marks is not None and wanted > line.max_marks:
                    raise ValueError("max_marks is below the number of targets.")
        elif self.task == "label":
            if all(set(line.labels) == set(line.ticks) and not line.spare for line in self.lines):
                raise ValueError("label needs at least one box to fill.")
        elif self.task == "colour":
            if not 2 <= len(self.colours) <= 4:
                raise ValueError("colour needs 2 to 4 colours.")
            missing = [c for c in self.colours if c not in self.palette]
            if missing:
                raise ValueError(f"palette must include {missing}.")
            seen: set[int] = set()
            for colour, values in self.colours.items():
                if seen & set(values):
                    raise ValueError("colour sets must not overlap.")
                seen |= set(values)
                if any(v not in all_ticks for v in values):
                    raise ValueError(f"colour {colour} has a value off every line.")
            if not seen:
                raise ValueError("colour needs at least one coloured value.")
        elif self.task in ("join-point", "join-line"):
            if not self.cards:
                raise ValueError(f"{self.task} needs cards.")
            for card in self.cards:
                if self.task == "join-point":
                    if card.line is not None:
                        raise ValueError("join-point cards use value, not line.")
                    if card.value is None and not card.pupil:
                        raise ValueError(f"card {card.id} needs a value.")
                    if card.value is not None and card.value not in all_ticks:
                        raise ValueError(f"card {card.id} value is not on a line.")
                else:
                    if card.value is not None or card.pupil:
                        raise ValueError("join-line cards use line, not value.")
                    if card.line is not None and card.line not in ids:
                        raise ValueError(f"card {card.id} names an unknown line.")
            if self.task == "join-line" and not any(c.line for c in self.cards):
                raise ValueError("join-line needs a card with a line.")
        else:  # jumps and show
            if len(self.jumps) != len(self.lines):
                raise ValueError("jumps needs one per line.")
            for line, jump in zip(self.lines, self.jumps, strict=True):
                jump_chain(line, jump)
        return self


# ---------------------------------------------------------------- generation


def _random_params(task: str | None, rng: random.Random) -> NumberLineMarkingParams:
    task = task or rng.choice(("mark", "label", "colour", "join-point", "jumps"))
    end = rng.choice((10, 20))
    ticks = tuple(range(end + 1))
    if task == "mark":
        if rng.random() < 0.5:
            k = rng.randint(1, 4)
            n = rng.randint(k, end - k)
            line = LineSpec(start=0, end=end, labels=ticks, targets=(n - k, n + k))
            words = f"Tap the numbers {k} less and {k} more than {n}."
        else:
            parity = rng.randrange(2)
            low = rng.randint(0, end - 5)
            high = rng.randint(low + 3, end)
            targets = tuple(v for v in range(low + 1, high) if v % 2 == parity)
            line = LineSpec(start=0, end=end, labels=ticks, targets=targets)
            words = f"Tap every {'even' if parity == 0 else 'odd'} number between {low} and {high}."
        return NumberLineMarkingParams(task="mark", lines=(line,), instruction=words)
    if task == "label":
        line = LineSpec(start=0, end=rng.choice((5, 7, 10)), labels=(0,))
        return NumberLineMarkingParams(task="label", lines=(line,), instruction="Write the number under each mark.")
    if task == "colour":
        end = rng.choice((10, 12))
        line = LineSpec(start=0, end=end, labels=tuple(range(end + 1)))
        return NumberLineMarkingParams(
            task="colour",
            lines=(line,),
            colours={"green": tuple(range(0, end + 1, 2)), "red": tuple(range(1, end + 1, 2))},
            palette=("green", "red"),
            instruction="Colour the even numbers green and the odd numbers red.",
        )
    if task == "join-point":
        line = LineSpec(start=0, end=end, labels=ticks)
        cards: list[CardSpec] = []
        for i, total in enumerate(rng.sample(range(1, end + 1), rng.randint(3, 6))):
            a = rng.randint(0, total)
            cards.append(CardSpec(id=f"c{i + 1}", label=f"{a} + {total - a}", value=total))
        return NumberLineMarkingParams(
            task="join-point",
            lines=(line,),
            cards=tuple(cards),
            instruction="Join each sum to its answer on the line.",
        )
    size = rng.randint(2, 6)
    jump = JumpSpec.model_validate({"from": 0, "size": size, "count": "to-end"})
    return NumberLineMarkingParams(
        task="jumps",
        lines=(LineSpec(start=0, end=end, labels=ticks),),
        jumps=(jump,),
        instruction=f"Jump in {size}s from 0 as far as you can.",
    )


_INSTRUCTIONS: dict[str, str] = {
    "mark": "Tap the numbers on the line.",
    "label": "Write the missing numbers.",
    "colour": "Colour the numbers.",
    "join-point": "Join each card to its number.",
    "join-line": "Join each card to its line.",
    "jumps": "Draw the jumps.",
    "show": "Look at the jumps.",
}


def _stimulus(p: NumberLineMarkingParams, instruction: str) -> dict[str, Any]:
    lines: list[dict[str, Any]] = []
    for i, line in enumerate(p.lines):
        lines.append(
            {
                "id": p.line_id(i),
                "start": line.start,
                "end": line.end,
                "step": line.step,
                "shape": line.shape,
                "labels": list(line.labels),
                "dots": list(line.dots),
                "spare": line.spare,
            }
        )
    out: dict[str, Any] = {"kind": "number_line_marking", "task": p.task, "instruction": instruction, "lines": lines}
    if p.task == "colour":
        out["palette"] = list(p.palette)
    if p.task in ("join-point", "join-line"):
        out["cards"] = [{"id": c.id, "label": c.label, **({"pupil": True} if c.pupil else {})} for c in p.cards]
    if p.task == "jumps":
        out["starts"] = [j.start for j in p.jumps]
    if p.task == "show":
        out["arcs"] = [[list(h) for h in jump_chain(line, j)] for line, j in zip(p.lines, p.jumps, strict=True)]
    return out


def example_response(p: NumberLineMarkingParams) -> dict[str, Any]:
    """A correct response for authored or generated `p` (spec `example()`)."""
    if p.task == "mark":
        return {"marks": [sorted(set(line.targets)) for line in p.lines]}
    if p.task == "label":
        return {
            "labels": [list(line.ticks) + ([None] if line.spare else []) for line in p.lines],
        }
    if p.task == "colour":
        by_value = {v: c for c, values in p.colours.items() for v in values}
        return {"colours": [{str(t): by_value[t] for t in line.ticks if t in by_value} for line in p.lines]}
    if p.task == "join-point":
        fallback = p.lines[0].ticks[0]
        joins = [{"card": c.id, "value": fallback if c.value is None else c.value} for c in p.cards]
        results = {c.id: fallback for c in p.cards if c.pupil and c.value is None}
        return {"joins": joins, **({"results": results} if results else {})}
    if p.task == "join-line":
        return {"joins": [{"card": c.id, "line": c.line} for c in p.cards if c.line is not None]}
    if p.task == "jumps":
        return {"jumps": [[list(h) for h in jump_chain(ln, j)] for ln, j in zip(p.lines, p.jumps, strict=True)]}
    return {}


# ---------------------------------------------------------------- checking


@dataclass(frozen=True)
class LineGrade:
    """The verdict and, per line or card, whether it was right."""

    verdict: Verdict
    items: tuple[bool, ...]


def _grade(items: Sequence[bool], reason: str | None) -> LineGrade:
    right = sum(items)
    if items and right == len(items):
        return LineGrade(Verdict(True, 1.0), tuple(items))
    return LineGrade(Verdict(False, right / len(items) if items else 0.0, reason), tuple(items))


def _invalid() -> LineGrade:
    return LineGrade(Verdict(False, 0.0, "invalid_value"), ())


def _seq(value: object, length: int | None = None) -> Sequence[object] | None:
    if not isinstance(value, (list, tuple)):
        return None
    items = cast("Sequence[object]", value)
    if len(items) > _MAX_ITEMS or (length is not None and len(items) != length):
        return None
    return items


def _ints(value: object) -> list[int] | None:
    items = _seq(value)
    if items is None or not all(is_strict_int(v) for v in items):
        return None
    return cast("list[int]", list(items))


def _mark(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    rows = _seq(response.get("marks"), len(p.lines))
    if rows is None:
        return _invalid()
    items: list[bool] = []
    reason: str | None = None
    for line, row in zip(p.lines, rows, strict=True):
        marks = _ints(row)
        if marks is None:
            return _invalid()
        got, want = set(marks), set(line.targets)
        ok = want <= got <= want | set(line.optional)
        if ok and line.max_marks is not None and len(got) > line.max_marks:
            ok = False
            reason = reason or "too_many"
        if not ok and reason is None:
            lost, extra = want - got, got - want - set(line.optional)
            if not set(line.ticks) >= got:
                reason = "off_line"
            elif len(lost) == 1 and len(extra) == 1 and abs(min(lost) - min(extra)) == line.step:
                reason = "off_by_one"
            elif lost:
                reason = "missing_point"
            else:
                reason = "extra_point"
        items.append(ok)
    return _grade(items, reason)


def _label(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    rows = _seq(response.get("labels"), len(p.lines))
    if rows is None:
        return _invalid()
    items: list[bool] = []
    reason: str | None = None
    for line, row in zip(p.lines, rows, strict=True):
        boxes = list(line.ticks)
        values = _seq(row)
        if values is None:
            return _invalid()
        if len(values) != len(boxes) + (1 if line.spare else 0):
            return LineGrade(Verdict(False, 0.0, "wrong_length"), ())
        if not all(v is None or is_strict_int(v) for v in values):
            return _invalid()
        got = cast("list[int | None]", list(values))
        wrong: list[tuple[int | None, int]] = [
            (g, t) for g, t in zip(got, boxes, strict=False) if t not in line.labels and g != t
        ]
        # A printed tick may be left blank or echoed, but never contradicted.
        wrong += [(g, t) for g, t in zip(got, boxes, strict=False) if t in line.labels and g not in (None, t)]
        if line.spare and got[-1] not in (None, line.end + line.step):
            wrong.append((got[-1], line.end + line.step))
        if wrong and reason is None:
            if any(g is None for g, _ in wrong):
                reason = "blank"
            elif all(g is not None and abs(g - t) == line.step for g, t in wrong):
                reason = "off_by_one"
            else:
                reason = "wrong_number"
        items.append(not wrong)
    return _grade(items, reason)


def _colour(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    rows = _seq(response.get("colours"), len(p.lines))
    if rows is None:
        return _invalid()
    want = {v: c for c, values in p.colours.items() for v in values}
    items: list[bool] = []
    reason: str | None = None
    for line, row in zip(p.lines, rows, strict=True):
        if not isinstance(row, Mapping) or len(cast("Mapping[object, object]", row)) > _MAX_ITEMS:
            return _invalid()
        got = cast("Mapping[object, object]", row)
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in got.items()):
            return _invalid()
        ok = True
        for tick in line.ticks:
            if tick not in want:
                continue  # a tick in no colour set may be anything
            have = got.get(str(tick))
            if have != want[tick]:
                ok = False
                reason = reason or ("missed_tick" if have is None else "wrong_colour")
        items.append(ok)
    return _grade(items, reason)


def _joins(response: Mapping[str, object], key: str, cards: Sequence[CardSpec]) -> dict[str, object] | None:
    """The one target each card was joined to, or None when malformed or a card is joined twice or unknown."""
    entries = _seq(response.get("joins"))
    if entries is None:
        return None
    ids = {c.id for c in cards}
    out: dict[str, object] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        e = cast("Mapping[str, object]", entry)
        card, target = e.get("card"), e.get(key)
        if not isinstance(card, str) or card not in ids or card in out:
            return None
        if key == "value" and not is_strict_int(target):
            return None
        if key == "line" and not isinstance(target, str):
            return None
        out[card] = target
    return out


def _join(
    p: NumberLineMarkingParams,
    response: Mapping[str, object],
    validator: Callable[[str, int], bool] | None,
) -> LineGrade:
    key = "value" if p.task == "join-point" else "line"
    got = _joins(response, key, p.cards)
    if got is None:
        return _invalid()
    results_raw = response.get("results", {})
    if not isinstance(results_raw, Mapping):
        return _invalid()
    results = cast("Mapping[str, object]", results_raw)
    items: dict[str, bool] = {}
    # Cards with identical labels are interchangeable: match their targets as a multiset.
    groups: dict[str, list[CardSpec]] = {}
    for card in p.cards:
        if card.pupil and card.value is None:
            chosen, typed = got.get(card.id), results.get(card.id)
            items[card.id] = (
                is_strict_int(chosen)
                and any(chosen in line.ticks for line in p.lines)
                and is_strict_int(typed)
                and chosen == typed
                and (validator is None or validator(card.id, typed))
            )
        else:
            groups.setdefault(card.label, []).append(card)
    for group in groups.values():
        pool: list[object] = [c.value if p.task == "join-point" else c.line for c in group]
        for card in sorted(group, key=lambda c: got.get(c.id) != (c.value if p.task == "join-point" else c.line)):
            target = got.get(card.id)
            if target in pool:
                pool.remove(target)
                items[card.id] = True
            else:
                items[card.id] = False
    ordered = [items[c.id] for c in p.cards]
    reason = None
    if not all(ordered):
        wrong = [c for c in p.cards if not items[c.id]]
        if any(c.id not in got for c in wrong):
            reason = "unjoined"
        elif p.task == "join-line" and any(c.line is None for c in wrong):
            reason = "extra_join"
        else:
            reason = "wrong_point" if p.task == "join-point" else "wrong_line"
    return _grade(ordered, reason)


def _jumps(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    rows = _seq(response.get("jumps"), len(p.lines))
    if rows is None:
        return _invalid()
    items: list[bool] = []
    reason: str | None = None
    for line, jump, row in zip(p.lines, p.jumps, rows, strict=True):
        hops = _seq(row)
        if hops is None:
            return _invalid()
        got: set[tuple[int, int]] = set()
        for hop in hops:
            pair = _ints(hop)
            if pair is None or len(pair) != 2:
                return _invalid()
            got.add((pair[0], pair[1]))
        want = jump_chain(line, jump)
        ok = got == set(want) and len(hops) == len(want)
        if not ok and reason is None:
            sizes = {b - a for a, b in got}
            if not got:
                reason = "missing_jumps"
            elif min(a for a, _ in got) != jump.start and jump.size > 0:
                reason = "wrong_start"
            elif sizes - {jump.size}:
                reason = "wrong_size"
            elif got < set(want):
                reason = "stopped_early"
            else:
                reason = "extra_jump"
        items.append(ok)
    landing = response.get("landing")
    if landing is not None:
        ends = _ints(landing)
        if ends is None or len(ends) != len(p.lines):
            return _invalid()
        for i, (line, jump, end) in enumerate(zip(p.lines, p.jumps, ends, strict=True)):
            if end != jump_chain(line, jump)[-1][1]:
                items[i] = False
                reason = reason or "wrong_landing"
    return _grade(items, reason)


def grade_number_line(
    p: NumberLineMarkingParams,
    response: object,
    *,
    validator: Callable[[str, int], bool] | None = None,
) -> LineGrade:
    """Check `response` against `p`. `validator(card_id, typed)` judges a `pupil` card's own result."""
    if p.task == "show":
        return LineGrade(Verdict(True, 1.0), ())
    if not isinstance(response, Mapping):
        return _invalid()
    r = cast("Mapping[str, object]", response)
    if p.task == "mark":
        return _mark(p, r)
    if p.task == "label":
        return _label(p, r)
    if p.task == "colour":
        return _colour(p, r)
    if p.task in ("join-point", "join-line"):
        return _join(p, r, validator)
    if p.task == "jumps":
        return _jumps(p, r)
    return _invalid()


def _broken(p: NumberLineMarkingParams) -> tuple[dict[str, Any], str]:
    """One near miss for `p`: the correct answer with one item removed or moved, and the reason it earns."""
    good = example_response(p)
    if p.task == "mark":
        i = next(i for i, line in enumerate(p.lines) if line.targets)
        marks = [list(row) for row in cast("list[list[int]]", good["marks"])]
        marks[i] = marks[i][1:]
        return {"marks": marks}, "missing_point"
    if p.task == "label":
        labels = [list(row) for row in cast("list[list[int | None]]", good["labels"])]
        for i, line in enumerate(p.lines):
            hidden = [j for j, t in enumerate(line.ticks) if t not in line.labels]
            if hidden:
                labels[i][hidden[0]] = line.ticks[hidden[0]] + line.step
                return {"labels": labels}, "off_by_one"
        i = next(i for i, line in enumerate(p.lines) if line.spare)
        labels[i][-1] = p.lines[i].end + 2 * p.lines[i].step
        return {"labels": labels}, "off_by_one"  # one step past what the spare box wants
    if p.task == "colour":
        colours = [dict(row) for row in cast("list[dict[str, str]]", good["colours"])]
        row = next(r for r in colours if r)
        del row[next(iter(row))]
        return {"colours": colours}, "missed_tick"
    if p.task in ("join-point", "join-line"):
        joins = list(cast("list[dict[str, Any]]", good["joins"]))
        return {**good, "joins": joins[1:]}, "unjoined"
    hops = [list(row) for row in cast("list[list[list[int]]]", good["jumps"])]
    hops[0] = hops[0][:-1]
    return {"jumps": hops}, "stopped_early" if hops[0] else "missing_jumps"


class NumberLineMarkingGenerator:
    """Native generator for `strata.maths.number_line_marking@1`."""

    ref = "strata.maths.number_line_marking"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return NumberLineMarkingParams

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
        return frozenset({"instruction"})

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        del ctx, data, step
        p = cast("NumberLineMarkingParams", params)
        if not p.lines:
            p = _random_params(p.task, rng)
        instruction = p.instruction or _INSTRUCTIONS[cast("str", p.task)]
        prompt = format_text(wording.prompt, instruction, {"instruction": instruction})
        say = format_text(wording.say, prompt, {"instruction": instruction})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=None,
            stimulus=_stimulus(p, prompt),
            key={"params": p.model_dump(mode="json", by_alias=True)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return grade_number_line(NumberLineMarkingParams.model_validate(key["params"]), response).verdict

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = NumberLineMarkingParams.model_validate(key["params"])
        good = example_response(p)
        if p.task == "show":
            return SampleResponses(valid=(good,))
        wrong, reason = _broken(p)
        return SampleResponses(
            valid=(good,),
            invalid=({}, {next(iter(good)): "bad"}),
            traps=(TrapResponse(response=wrong, misconception=reason),),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = NumberLineMarkingParams.model_validate(key["params"])
        if not grade_number_line(p, example_response(p)).verdict.correct:
            issues.append("The example response is not accepted.")
        text = built.stimulus
        leaked = {"targets", "optional", "max_marks", "colours"} & set(text)
        for line in cast("list[dict[str, Any]]", text.get("lines", [])):
            leaked |= {"targets", "optional", "max_marks"} & set(line)
        for card in cast("list[dict[str, Any]]", text.get("cards", [])):
            leaked |= {"value", "line"} & set(card)
        if leaked:
            issues.append(f"Stimulus must not leak {sorted(leaked)}.")
        return issues
