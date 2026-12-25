"""Number line marking generator and `Verdict` checker (`strata.maths.number_line_marking@1`).

Mark, label, colour, hop along and join to points on whole-number lines (learning-research spec
`family-number-line-marking`). The caller supplies the values (what a picture or a sum is worth is not worked out here);
this module only checks what was tapped. Every `items` list follows the lines (`mark`, `label`, `colour`, `jumps`) or
the cards (`join-point`, `join-line`), so a board can keep what is right and clear the rest. No pixel tolerance: the
board snaps to a tick before it records.

The `number-line-drawing` spec adds chains of unequal jumps, boxes on chosen ticks only, pictures on a line, `join-pairs`
and `steps`. Every addition is an optional field, so earlier params and their responses mean what they did.

Its Year 2 addendum takes lines to 1000 with `snap` positions between the ticks, printed first arcs (`jumps[].given`) and
`ask="landings"`: a label box under each arc end the learner draws."""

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
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "JumpSpec",
    "LineGrade",
    "LineSpec",
    "NumberLineMarkingGenerator",
    "NumberLineMarkingParams",
    "PictureSpec",
    "example_response",
    "grade_number_line",
    "jump_chain",
]

Task = Literal["mark", "label", "colour", "join-point", "join-line", "jumps", "show", "join-pairs", "steps"]
Shape = Literal["straight", "vertical", "zigzag", "spiral"]

_MAX_TICKS = 81
_UNLABELLED_TICKS = 31  # a longer line says which of its ticks are printed
_MAX_ITEMS = 200  # bound on any list in a response, so a hostile one cannot cost much


class PictureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    at: int
    asset: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=60)


class LineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str | None = None
    start: int = Field(ge=0, le=1000)
    end: int = Field(ge=0, le=1000)
    step: int = Field(default=1, ge=1)
    snap: int | None = Field(default=None, ge=1)  # the positions a mark or join may take; default `step`
    shape: Shape = "straight"
    labels: tuple[int, ...] = ()
    dots: tuple[int, ...] = ()
    targets: tuple[int, ...] = ()
    optional: tuple[int, ...] = ()
    max_marks: int | None = Field(default=None, ge=1, le=81)
    spare: bool = False  # one extra label box past the end, which may stay blank or hold the next number
    # label: the ticks that get a box, when not every unprinted one does; jumps: a box under each arc drawn
    ask: tuple[int, ...] | Literal["landings"] = ()
    pictures: tuple[PictureSpec, ...] = Field(default=(), max_length=10)

    @property
    def ticks(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.end + 1, self.step))

    @property
    def positions(self) -> range:
        return range(self.start, self.end + 1, self.snap or self.step)

    @property
    def asked(self) -> tuple[int, ...]:
        return () if isinstance(self.ask, str) else self.ask

    @model_validator(mode="after")
    def _check(self) -> LineSpec:
        if not self.start < self.end:
            raise ValueError(f"line start ({self.start}) must be below end ({self.end}).")
        if (self.end - self.start) % self.step:
            raise ValueError(f"step {self.step} does not divide {self.end - self.start}.")
        if self.snap is not None and self.step % self.snap:
            raise ValueError(f"snap {self.snap} does not divide the step.")
        if (self.end - self.start) // self.step + 1 > _UNLABELLED_TICKS and not self.labels:
            raise ValueError(f"a line with more than {_UNLABELLED_TICKS} ticks says which are labelled.")
        if len(self.ticks) > _MAX_TICKS:
            raise ValueError(f"a line has at most {_MAX_TICKS} ticks.")
        ticks = set(self.ticks)
        if [p.at for p in self.pictures if p.at not in ticks]:
            raise ValueError("pictures must stand on the line's ticks.")
        if self.ask == "landings" and self.spare:
            raise ValueError("a line has ask or spare, not both.")
        if self.asked:
            if len(set(self.asked)) != len(self.asked) or set(self.asked) & set(self.labels):
                raise ValueError("ask must name different ticks, none of them printed in labels.")
            if self.spare:
                raise ValueError("a line has ask or spare, not both.")
        if len(set(self.targets)) > _MAX_ITEMS:
            raise ValueError(f"a line asks for at most {_MAX_ITEMS} marks.")
        positions = self.positions
        for name, values, where in (
            ("labels", self.labels, ticks),
            ("dots", self.dots, ticks),
            ("targets", self.targets, positions),
            ("optional", self.optional, positions),
            ("ask", self.asked, ticks),
        ):
            off = [v for v in values if v not in where]
            if off:
                raise ValueError(f"{name} {off} are not on the line.")
        return self


class JumpSpec(BaseModel):
    """Equal jumps (`size`, `count`) or a chain of `sizes`; negative goes back. `alternatives` are other accepted
    orders of the same `sizes`, for a split whose order the page does not fix."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    start: int = Field(alias="from", serialization_alias="from")
    size: int | None = None
    count: int | Literal["to-end"] | None = None
    sizes: tuple[int, ...] = Field(default=(), max_length=10)
    alternatives: tuple[tuple[int, ...], ...] = Field(default=(), max_length=10)
    given: int = Field(default=0, ge=0, le=80)  # this many arcs from `from` are printed; the learner draws the rest

    @model_validator(mode="after")
    def _check(self) -> JumpSpec:
        if self.sizes:
            if self.size is not None or self.count is not None:
                raise ValueError("a jump has sizes, or size and count, not both.")
            if 0 in self.sizes:
                raise ValueError("a jump size must not be 0.")
            if any(sorted(other) != sorted(self.sizes) for other in self.alternatives):
                raise ValueError("an alternative is another order of the same sizes.")
            return self
        if self.alternatives:
            raise ValueError("alternatives need sizes.")
        if self.size is None or self.count is None:
            raise ValueError("a jump needs sizes, or size and count.")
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


def jump_chain(line: LineSpec, jump: JumpSpec, sizes: Sequence[int] | None = None) -> list[tuple[int, int]]:
    """The hops `[from, to]` of `jump` on `line`; `to-end` stops at the last landing inside the line. `sizes` picks one
    of the jump's `alternatives` instead of its own order."""
    ticks = set(line.ticks)
    if jump.start not in ticks:
        raise ValueError(f"a jump starts at {jump.start}, which is not on the line.")
    out: list[tuple[int, int]] = []
    here = jump.start
    to_end = jump.count == "to-end"
    steps = sizes or jump.sizes
    if not steps:
        count = _MAX_TICKS if to_end else cast("int", jump.count)
        steps = (cast("int", jump.size),) * count
    for size in steps:
        there = here + size
        if there not in ticks:
            if to_end and (there < line.start or there > line.end):
                break
            raise ValueError(f"a jump lands at {there}, which is not on the line.")
        out.append((here, there))
        here = there
    if len(out) <= jump.given:
        raise ValueError("a jump makes no hop inside the line.")
    return out


class NumberLineMarkingParams(PooledParams):
    """Authored lines, or none of them and a seeded random question (`task` picks which kind)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task | None = None
    lines: tuple[LineSpec, ...] = Field(default=(), max_length=6)
    colours: dict[str, tuple[int, ...]] = Field(default_factory=dict)
    palette: tuple[str, ...] = ()
    jumps: tuple[JumpSpec | None, ...] = ()  # None only in join-line, for a line with no arcs
    pairs: tuple[tuple[int, int], ...] = Field(default=(), max_length=15)  # join-pairs
    optional: tuple[int, ...] = Field(default=(), max_length=_MAX_TICKS)  # join-pairs: self-pairs that are ignored
    distance: int | None = Field(default=None, ge=1, le=30)  # steps
    step_lengths: dict[str, int] = Field(default_factory=dict[str, int], max_length=4)  # steps: walker to length
    cards: tuple[CardSpec, ...] = Field(default=(), max_length=20)
    instruction: str | None = None

    def line_id(self, i: int) -> str:
        return self.lines[i].id or f"L{i + 1}"

    @model_validator(mode="after")
    def _check(self) -> NumberLineMarkingParams:
        if (self.pairs or self.optional) and self.task != "join-pairs":
            raise ValueError("pairs and optional are for join-pairs.")
        if (self.distance is not None or self.step_lengths) and self.task != "steps":
            raise ValueError("distance and step_lengths are for steps.")
        if self.task != "label" and any(line.asked for line in self.lines):
            raise ValueError("ask naming ticks is only for label.")
        if self.task != "jumps" and any(line.ask == "landings" for line in self.lines):
            raise ValueError("ask landings is only for jumps.")
        if self.task != "jumps" and any(j is not None and j.given for j in self.jumps):
            raise ValueError("given arcs are only for jumps.")
        if self.task == "steps":
            if self.lines or self.colours or self.cards or self.jumps or self.palette:
                raise ValueError("steps takes only distance and step_lengths.")
            if self.distance is None or not self.step_lengths:
                raise ValueError("steps needs distance and step_lengths.")
            for name, length in self.step_lengths.items():
                if not 1 <= len(name) <= 40 or length < 1 or self.distance % length:
                    raise ValueError("every step length needs a short name and must divide the distance.")
            return self
        if not self.lines:
            if self.colours or self.cards or self.jumps or self.palette:
                raise ValueError("colours, cards, jumps and palette need lines.")
            if self.task in ("join-line", "join-pairs", "show"):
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
        all_positions = {t for line in self.lines for t in line.positions}
        if self.task == "mark":
            if not any(line.targets for line in self.lines):
                raise ValueError("mark needs targets.")
            for line in self.lines:
                wanted = len(set(line.targets))
                if line.max_marks is not None and wanted > line.max_marks:
                    raise ValueError("max_marks is below the number of targets.")
        elif self.task == "label":
            if all(set(line.labels) == set(line.ticks) and not line.spare and not line.ask for line in self.lines):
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
        elif self.task == "join-pairs":
            if len(self.lines) != 1 or not self.pairs:
                raise ValueError("join-pairs needs one line and 1 to 15 pairs.")
            values = [v for pair in self.pairs for v in pair] + list(self.optional)
            if any(v not in all_ticks for v in values):
                raise ValueError("pairs and optional must be ticks of the line.")
            if len({frozenset(pair) for pair in self.pairs}) != len(self.pairs):
                raise ValueError("pairs must be different.")
        elif self.task in ("join-point", "join-line"):
            if self.task == "join-line" and self.jumps:
                if len(self.jumps) != len(self.lines):
                    raise ValueError("jumps needs one entry per line (null for none).")
                for line, jump in zip(self.lines, self.jumps, strict=True):
                    if jump is not None:
                        jump_chain(line, jump)
            if not self.cards:
                raise ValueError(f"{self.task} needs cards.")
            for card in self.cards:
                if self.task == "join-point":
                    if card.line is not None:
                        raise ValueError("join-point cards use value, not line.")
                    if card.value is None and not card.pupil:
                        raise ValueError(f"card {card.id} needs a value.")
                    if card.value is not None and card.value not in all_positions:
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
                if jump is None:
                    raise ValueError(f"{self.task} needs a jump for every line.")
                for sizes in (jump.sizes, *jump.alternatives):
                    chain = jump_chain(line, jump, sizes)
                    if chain[: jump.given] != jump_chain(line, jump)[: jump.given]:
                        raise ValueError("every order starts with the printed arcs.")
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
        line = LineSpec(start=0, end=end, labels=(0,))
        return NumberLineMarkingParams(task="label", lines=(line,), instruction="Write the number under each mark.")
    if task == "colour":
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
    "join-pairs": "Join the pairs of numbers.",
    "steps": "Count the steps.",
}


def _jump_list(p: NumberLineMarkingParams) -> list[JumpSpec]:
    """The jumps of a `jumps` or `show` question, where validation has ruled out None."""
    return cast("list[JumpSpec]", list(p.jumps))


def _walks(p: NumberLineMarkingParams) -> dict[str, int]:
    """The number of steps each walker takes."""
    return {name: cast("int", p.distance) // length for name, length in p.step_lengths.items()}


def _stimulus(p: NumberLineMarkingParams, instruction: str) -> dict[str, Any]:
    lines: list[dict[str, Any]] = []
    for i, line in enumerate(p.lines):
        shown: dict[str, Any] = {}
        # Left out when unused, so a line without them is sent as before.
        if line.ask:
            shown["ask"] = line.ask if line.ask == "landings" else sorted(line.asked)
        if line.snap is not None and line.snap != line.step:
            shown["snap"] = line.snap
        if line.pictures:
            shown["pictures"] = [x.model_dump() for x in line.pictures]
        lines.append(
            {
                **shown,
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
        out["starts"] = [j.start for j in _jump_list(p)]
        if any(j.given for j in _jump_list(p)):
            out["given"] = [
                [list(h) for h in jump_chain(line, j)[: j.given]]
                for line, j in zip(p.lines, _jump_list(p), strict=True)
            ]
    if p.task == "show" or (p.task == "join-line" and p.jumps):
        out["arcs"] = [
            [] if j is None else [list(h) for h in jump_chain(line, j)]
            for line, j in zip(p.lines, p.jumps, strict=True)
        ]
    if p.task == "steps":
        out["places"] = [0, p.distance]
        out["walkers"] = [{"name": name, "length": length} for name, length in p.step_lengths.items()]
    return out


def _to_draw(line: LineSpec, jump: JumpSpec, sizes: Sequence[int] | None = None) -> list[tuple[int, int]]:
    """The hops the learner draws: the chain without the printed ones."""
    return jump_chain(line, jump, sizes)[jump.given :]


def example_response(p: NumberLineMarkingParams) -> dict[str, Any]:
    """A correct response for authored or generated `p` (spec `example()`)."""
    if p.task == "mark":
        return {"marks": [sorted(set(line.targets)) for line in p.lines]}
    if p.task == "label":
        return {
            "labels": [
                {str(t): t for t in sorted(line.asked)}
                if line.asked
                else list(line.ticks) + ([None] if line.spare else [])
                for line in p.lines
            ],
        }
    if p.task == "join-pairs":
        return {"joins": [list(pair) for pair in p.pairs]}
    if p.task == "steps":
        return {"answers": _walks(p), "steps": _walks(p)}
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
        drawn = [_to_draw(ln, j) for ln, j in zip(p.lines, _jump_list(p), strict=True)]
        out: dict[str, Any] = {"jumps": [[list(h) for h in hops] for hops in drawn]}
        if any(line.ask == "landings" for line in p.lines):
            out["labels"] = [
                {str(b): b for _, b in hops} if line.ask == "landings" else {}
                for line, hops in zip(p.lines, drawn, strict=True)
            ]
        return out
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
            if any(v not in line.positions for v in got):
                reason = "off_line"
            elif len(lost) == 1 and len(extra) == 1 and abs(min(lost) - min(extra)) == (line.snap or line.step):
                reason = "off_by_one"
            elif lost:
                reason = "missing_point"
            else:
                reason = "extra_point"
        items.append(ok)
    return _grade(items, reason)


def _asked(line: LineSpec, row: object) -> tuple[bool, str | None] | None:
    """Whether every asked box holds its tick's value, and why not; None for a malformed row."""
    if not isinstance(row, Mapping):
        return None
    got = cast("Mapping[object, object]", row)
    if not set(got) <= {str(t) for t in line.asked} or not all(v is None or is_strict_int(v) for v in got.values()):
        return None
    wrong = [(got.get(str(t)), t) for t in line.asked if got.get(str(t)) != t]
    if not wrong:
        return True, None
    if any(g is None for g, _ in wrong):
        return False, "blank"
    near = all(abs(cast("int", g) - t) == line.step for g, t in wrong)
    return False, "off_by_one" if near else "wrong_number"


def _label(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    rows = _seq(response.get("labels"), len(p.lines))
    if rows is None:
        return _invalid()
    items: list[bool] = []
    reason: str | None = None
    for line, row in zip(p.lines, rows, strict=True):
        if line.asked:
            found = _asked(line, row)
            if found is None:
                return _invalid()
            reason = reason or found[1]
            items.append(found[0])
            continue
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
                and any(chosen in line.positions for line in p.lines)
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
    jumps = _jump_list(p)
    landings: list[int] = []
    taken: list[list[tuple[int, int]]] = []  # the accepted chain of each line, whose landings are labelled
    for line, jump, row in zip(p.lines, jumps, rows, strict=True):
        hops = _seq(row)
        if hops is None:
            return _invalid()
        drawn: list[tuple[int, int]] = []
        for hop in hops:
            pair = _ints(hop)
            if pair is None or len(pair) != 2:
                return _invalid()
            drawn.append((pair[0], pair[1]))
        want = _to_draw(line, jump)
        accepted = want
        landings.append(want[-1][1])
        if jump.given or line.ask == "landings":
            # The rest of the chain, in order; stopping early is its own fault.
            orders = (jump.sizes, *jump.alternatives) if jump.sizes else (None,)
            chains = [_to_draw(line, jump, sizes) for sizes in orders]
            ok = drawn in chains
            if ok:
                accepted = drawn
            if not ok:
                short = bool(drawn) and any(drawn == c[: len(drawn)] for c in chains)
                reason = reason or ("short" if short else "wrong_jumps" if drawn else "missing_jumps")
            items.append(ok)
            taken.append(accepted)
            continue
        if jump.sizes:
            # A chain of unequal jumps is read in order: each hop starts where the one before landed.
            ok = any(drawn == _to_draw(line, jump, sizes) for sizes in (jump.sizes, *jump.alternatives))
            if not ok:
                reason = reason or ("wrong_jumps" if drawn else "missing_jumps")
            items.append(ok)
            taken.append(accepted)
            continue
        got = set(drawn)
        ok = got == set(want) and len(hops) == len(want)
        if not ok and reason is None:
            sizes = {b - a for a, b in got}
            if not got:
                reason = "missing_jumps"
            elif min(a for a, _ in got) != jump.start and cast("int", jump.size) > 0:
                reason = "wrong_start"
            elif sizes - {jump.size}:
                reason = "wrong_size"
            elif got < set(want):
                reason = "stopped_early"
            else:
                reason = "extra_jump"
        items.append(ok)
        taken.append(accepted)
    if any(line.ask == "landings" for line in p.lines):
        labels = _seq(response.get("labels"), len(p.lines))
        if labels is None:
            return _invalid()
        for i, (line, chain, raw) in enumerate(zip(p.lines, taken, labels, strict=True)):
            if not isinstance(raw, Mapping) or len(cast("Mapping[object, object]", raw)) > _MAX_ITEMS:
                return _invalid()
            got_labels = cast("Mapping[object, object]", raw)
            if line.ask != "landings":
                if got_labels:
                    return _invalid()
                continue
            ends = [str(b) for _, b in chain]
            if not all(isinstance(k, str) and (v is None or is_strict_int(v)) for k, v in got_labels.items()):
                return _invalid()
            # A box under an arc that should not be there is judged with the arcs, not here.
            typed = [(got_labels.get(end), int(end)) for end in ends]
            if any(v is not None and v != end for v, end in typed):
                items[i] = False
                reason = reason or "wrong_label"
            elif any(v is None for v, _ in typed):
                items[i] = False
                reason = reason or "blank"
    landing = response.get("landing")
    if landing is not None:
        ends = _ints(landing)
        if ends is None or len(ends) != len(p.lines):
            return _invalid()
        for i, (want_end, end) in enumerate(zip(landings, ends, strict=True)):
            if end != want_end:
                items[i] = False
                reason = reason or "wrong_landing"
    return _grade(items, reason)


def _join_pairs(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    entries = _seq(response.get("joins"))
    if entries is None:
        return _invalid()
    got: set[frozenset[int]] = set()
    for entry in entries:
        pair = _ints(entry)
        if pair is None or len(pair) != 2:
            return _invalid()
        got.add(frozenset(pair))
    want = [frozenset(pair) for pair in p.pairs]
    extra = got - set(want) - {frozenset((v,)) for v in p.optional}
    items = tuple(pair in got for pair in want)
    if all(items) and not extra:
        return LineGrade(Verdict(True, 1.0), items)
    score = sum(items) / (len(items) + len(extra))
    return LineGrade(Verdict(False, score, "wrong_pair" if extra else "missing_point"), items)


def _steps(p: NumberLineMarkingParams, response: Mapping[str, object]) -> LineGrade:
    """Only the typed `answers` are scored; the steps laid on the board (`steps`) are working."""
    raw = response.get("answers")
    want = _walks(p)
    if not isinstance(raw, Mapping):
        return _invalid()
    got = cast("Mapping[object, object]", raw)
    if not set(got) <= set(want) or not all(v is None or is_strict_int(v) for v in got.values()):
        return _invalid()
    items = [got.get(name) == count for name, count in want.items()]
    wrong = [(got.get(name), count) for name, count in want.items() if got.get(name) != count]
    reason = None
    if any(g is None for g, _ in wrong):
        reason = "blank"
    elif wrong:
        reason = "off_by_one" if all(abs(cast("int", g) - c) == 1 for g, c in wrong) else "wrong_number"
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
    if p.task == "join-pairs":
        return _join_pairs(p, r)
    if p.task == "steps":
        return _steps(p, r)
    return _invalid()


def _broken(p: NumberLineMarkingParams) -> tuple[dict[str, Any], str]:
    """One near miss for `p`: the correct answer with one item removed or moved, and the reason it earns."""
    good = example_response(p)
    if p.task == "mark":
        i = next(i for i, line in enumerate(p.lines) if line.targets)
        marks = [list(row) for row in cast("list[list[int]]", good["marks"])]
        marks[i] = marks[i][1:]
        return {"marks": marks}, "missing_point"
    if p.task == "join-pairs":
        return {"joins": cast("list[list[int]]", good["joins"])[1:]}, "missing_point"
    if p.task == "steps":
        answers = dict(cast("dict[str, int]", good["answers"]))
        name = next(iter(answers))
        answers[name] += 1
        return {**good, "answers": answers}, "off_by_one"
    if p.task == "label":
        asked = next((i for i, line in enumerate(p.lines) if line.asked), None)
        if asked is not None:
            rows = list(cast("list[Any]", good["labels"]))
            rows[asked] = {k: v for k, v in rows[asked].items() if k != next(iter(rows[asked]))}
            return {"labels": rows}, "blank"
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
    if _jump_list(p)[0].given or p.lines[0].ask == "landings":
        return {**good, "jumps": hops}, "short" if hops[0] else "missing_jumps"
    if _jump_list(p)[0].sizes:
        return {"jumps": hops}, "wrong_jumps" if hops[0] else "missing_jumps"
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
        params = drawn(params, rng)
        del ctx, data, step
        p = cast("NumberLineMarkingParams", params)
        if not p.lines and p.task != "steps":
            p = _random_params(p.task, rng)
        instruction = p.instruction or _INSTRUCTIONS[cast("str", p.task)]
        prompt = format_text(wording.prompt, instruction, {"instruction": instruction})
        say = format_text(wording.say, prompt, {"instruction": instruction})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=None,
            stimulus=_stimulus(p, prompt),
            # Defaults are left out so an older release, which forbids fields it does not know, can still mark the round.
            key={"params": p.model_dump(mode="json", by_alias=True, exclude_defaults=True)},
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
        leaked = {"targets", "optional", "max_marks", "colours", "pairs", "sizes", "alternatives"} & set(text)
        for line in cast("list[dict[str, Any]]", text.get("lines", [])):
            leaked |= {"targets", "optional", "max_marks"} & set(line)
        for card in cast("list[dict[str, Any]]", text.get("cards", [])):
            leaked |= {"value", "line"} & set(card)
        if leaked:
            issues.append(f"Stimulus must not leak {sorted(leaked)}.")
        return issues
