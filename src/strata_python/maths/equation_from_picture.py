"""`strata.maths.equation_from_picture@1`: write the number sentence or sentences a picture shows (MEP spec
`family-equation-from-picture`).

The picture is groups of things (`scene`); `partitions` say which splits of them count as "in the picture" and
`removed` names a crossed-out or eaten group. A sentence passes when it is true and matches the picture, not merely true
("4+1=5" is true but a picture of 2 and 3 does not show it). The stimulus draws items and never writes a count.

Decisions where the spec leaves room:
- A slot template with no printed token is free (any length up to the operand limit); one with a printed token fixes the
  length and those tokens ("fixed: one stated form per picture").
- A slot with no blank is a printed worked example: it counts for nothing and repeating it is a repeat.
- `require` omitted: every slot for `fixed` and `change`, two facts of each sign for `family`, one sentence for `open`;
  always capped at how many distinct sentences the picture has (a double has only one addition).
- The stimulus sends the laid-out `picture_scene` data rather than the bare groups, so `PictureScene` draws it."""

# ruff: noqa: RUF001, RUF003, S101
# The minus sign is the tile the learner sees; asserts restate what the params already checked.

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import scene as scenes
from strata_python.equations import Sentence, Side, parse
from strata_python.exercises import Verdict
from strata_python.maths._common import format_text
from strata_python.maths._equation_composer import (
    ComposerParams,
    check_composer,
    composer_feedback,
    composer_stimulus,
    example_composer,
)
from strata_python.maths._picture_family import literal
from strata_python.maths._stated_composer import (
    StatedParams,
    check_stated,
    example_stated,
    stated_feedback,
    stated_stimulus,
)
from strata_python.maths._times_composer import TimesParams, check_times, example_times, times_feedback, times_stimulus
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    ItemFeedback,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "MESSAGES",
    "EquationFromPictureGenerator",
    "EquationGeneratorParams",
    "EquationPictureParams",
    "accepts",
    "all_sentences",
    "build_stimulus",
    "check_equation_from_picture",
    "example",
    "required",
    "slot_feedback",
]

Mode = Literal["fixed", "family", "open", "change"]
MINUS = "−"
TILES: tuple[str, ...] = (*(str(n) for n in range(21)), "+", MINUS, "=")
MESSAGES: dict[str, str] = {
    "invalid_value": "Make a number sentence with one = sign",
    "wrong_form": "Keep the tiles that are already there",
    "too_many_operands": "Use fewer numbers",
    "false_equation": "Count both sides again",
    "not_in_picture": "Which things in the picture is that?",
    "repeat": "Find a different one",
}
_COLOURS = scenes.COLOURS


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Group(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    kind: str = Field(min_length=1, max_length=20)
    count: int = Field(ge=0, le=20)
    attrs: dict[str, str | int] | None = None

    @model_validator(mode="after")
    def _attrs(self) -> Group:
        attrs = self.attrs or {}
        if set(attrs) - {"colour", "pence"}:
            raise ValueError("attrs may hold colour and pence")
        if "colour" in attrs and attrs["colour"] not in _COLOURS:
            raise ValueError(f"unknown colour {attrs['colour']!r}")
        if "pence" in attrs and attrs["pence"] not in (1, 2, 5, 10, 20, 50, 100, 200):
            raise ValueError("pence must be a coin")
        return self


class Slot(_Frozen):
    template: tuple[str, ...] = Field(min_length=1, max_length=15)


class Require(_Frozen):
    add: int = Field(default=0, ge=0, le=8)
    sub: int = Field(default=0, ge=0, le=8)
    min: int = Field(default=0, ge=0, le=8)


class EquationPictureParams(_Frozen):
    mode: Mode
    scene: tuple[Group, ...] = Field(min_length=1, max_length=4)
    partitions: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = Field(default=(), max_length=4)
    removed: str | None = None
    symbols: dict[str, int] = Field(default_factory=dict[str, int], max_length=1)
    slots: tuple[Slot, ...] = Field(min_length=1, max_length=4)
    order: Literal["any", "as_drawn"] = "any"
    require: Require | None = None
    operands_max: int | None = Field(default=None, ge=2, le=4)
    instruction: str = Field(default="Write the number sentence for the picture.", max_length=200)

    @model_validator(mode="after")
    def _check(self) -> EquationPictureParams:
        ids = [g.id for g in self.scene]
        if len(set(ids)) != len(ids):
            raise ValueError("group ids must be unique")
        for split in self.partitions:
            named = [*split[0], *split[1]]
            if not split[0] or not split[1] or len(set(named)) != len(named) or set(named) - set(ids):
                raise ValueError("a partition is two non-empty, disjoint lists of group ids")
        if self.removed is not None and self.removed not in ids:
            raise ValueError("removed must name a group")
        if self.mode == "change" and self.removed is None:
            raise ValueError("change needs a removed group")
        if self.removed is None and not self.partitions:
            raise ValueError("a picture needs partitions or a removed group")
        for name, value in self.symbols.items():
            if not name or name.isdigit() or name in ("+", "-", MINUS, "=", "_") or not 0 <= value <= 100:
                raise ValueError("bad symbol")
        allowed = set(TILES) | {"-", "_"} | set(self.symbols)
        if any(token not in allowed for slot in self.slots for token in slot.template):
            raise ValueError("unknown token in a slot template")
        if not any("_" in slot.template for slot in self.slots):
            raise ValueError("at least one slot needs a blank")
        for slot in self.slots:
            if "_" not in slot.template and parse(list(slot.template), self.symbols) is None:
                raise ValueError("a worked example must be a sentence")
        asked = required(self)
        if not (asked.add or asked.sub or asked.min):
            raise ValueError("the picture has no sentence left to ask for")
        return self

    @property
    def max_operands(self) -> int:
        return self.operands_max or (4 if self.mode == "open" else 2)

    @property
    def whole(self) -> int:
        return sum(g.count for g in self.scene)


# ---------------------------------------------------------------- what the picture shows


def _sum_side(terms: Sequence[int]) -> Side:
    return Side(tuple(terms), ("+",) * (len(terms) - 1))


def _diff(a: int, b: int) -> Side:
    return Side((a, b), ("-",))


def _additions(p: EquationPictureParams) -> list[tuple[int, ...]]:
    """Each addend list the picture shows, in drawn order."""
    counts = {g.id: g.count for g in p.scene}
    position = {g.id: i for i, g in enumerate(p.scene)}
    found: list[tuple[int, ...]] = []
    for split in p.partitions:
        blocks = sorted(split, key=lambda block: min(position[i] for i in block))
        found.append(tuple(sum(counts[i] for i in block) for block in blocks))
    if p.mode == "open" and len(p.scene) > 1:
        found.append(tuple(g.count for g in p.scene))
    return found


def all_sentences(p: EquationPictureParams) -> dict[str, Sentence]:
    """Every distinct sentence this picture accepts, keyed by its canonical spelling."""
    sentences: list[Sentence] = []
    if p.removed is not None:
        w = p.whole
        r = next(g.count for g in p.scene if g.id == p.removed)
        sentences.append(Sentence(_diff(w, r), _sum_side((w - r,))))
        if p.mode == "change":
            sentences.append(Sentence(_diff(w, w - r), _sum_side((r,))))
    additions = [] if p.mode == "change" else _additions(p)
    expressions: dict[int, list[Side]] = {}  # by total, for "6+6 = 8+4" in open pictures
    for parts in additions:
        total = sum(parts)
        orders = [parts] if p.order == "as_drawn" else sorted(set(itertools.permutations(parts)))
        for order in orders:
            if len(order) <= p.max_operands:
                sentences.append(Sentence(_sum_side(order), _sum_side((total,))))
                expressions.setdefault(total, []).append(_sum_side(order))
        if len(parts) == 2:
            a, b = parts
            sentences.append(Sentence(_diff(total, a), _sum_side((b,))))
            sentences.append(Sentence(_diff(total, b), _sum_side((a,))))
    if p.mode == "open" and len(p.scene) > 2 and p.max_operands >= len(p.scene):
        # One line that takes groups away from the whole one by one, "18-5-4-3=6".
        counts = [g.count for g in p.scene]
        for left in range(len(counts)):
            for taken in itertools.permutations(counts[:left] + counts[left + 1 :]):
                chain = Side((sum(counts), *taken), ("-",) * len(taken))
                sentences.append(Sentence(chain, _sum_side((counts[left],))))
    if p.mode == "open":
        for sides in expressions.values():
            for a, b in itertools.combinations(sides, 2):
                if sorted(a.terms) != sorted(b.terms):
                    sentences.append(Sentence(a, b))
    return {s.canonical(): s for s in sentences if len(s.left.terms) <= p.max_operands}


def _worked(p: EquationPictureParams) -> set[str]:
    found: set[str] = set()
    for slot in p.slots:
        if "_" not in slot.template:
            sentence = parse(list(slot.template), p.symbols)
            assert sentence is not None  # checked by the params
            found.add(sentence.canonical())
    return found


def _fits(template: Sequence[str], tokens: Sequence[object]) -> bool:
    if all(t == "_" for t in template):
        return True
    if len(tokens) != len(template):
        return False
    minus = ("-", MINUS)
    return all(
        want == "_" or want == got or (want in minus and got in minus)
        for want, got in zip(template, tokens, strict=True)
    )


def required(p: EquationPictureParams) -> Require:
    """What is asked for, capped at what the picture has."""
    want = p.require
    if want is None:
        open_slots = sum("_" in s.template for s in p.slots)
        if p.mode == "family":
            want = Require(add=2, sub=2)
        elif p.mode == "open":
            want = Require(min=1)
        else:
            want = Require(min=open_slots)
    have = {k: s for k, s in all_sentences(p).items() if k not in _worked(p)}
    add = sum(not s.subtracts for s in have.values())
    return Require(add=min(want.add, add), sub=min(want.sub, len(have) - add), min=min(want.min, len(have)))


# ---------------------------------------------------------------- judging


def _judge(p: EquationPictureParams, response: object) -> tuple[list[str | None], list[Sentence]] | None:
    """Per slot: None (empty or worked), "" (good) or a fault name; with the good sentences. None: not a response."""
    if not isinstance(response, Mapping):
        return None
    raw = cast("Mapping[str, object]", response).get("sentences")
    if not isinstance(raw, (list, tuple)):
        return None
    given = cast("Sequence[object]", raw)
    if len(given) > len(p.slots):
        return None
    shown = all_sentences(p)
    seen = _worked(p)
    faults: list[str | None] = []
    good: list[Sentence] = []
    for slot, tokens in itertools.zip_longest(p.slots, given, fillvalue=()):
        assert isinstance(slot, Slot)  # given is no longer than the slots
        if not isinstance(tokens, (list, tuple)):
            faults.append("invalid_value")
            continue
        items = cast("Sequence[object]", tokens)
        if not items or "_" not in slot.template:
            faults.append(None)
            continue
        # A templated sentence sent with a blank still in it is unfinished, not malformed.
        if "_" in items:
            faults.append(None)
            continue
        sentence = parse(items, p.symbols)
        if sentence is None:
            faults.append("invalid_value")
        elif max(len(sentence.left.terms), len(sentence.right.terms)) > p.max_operands:
            faults.append("too_many_operands")
        elif not _fits(slot.template, items):
            faults.append("wrong_form")
        elif not sentence.true:
            faults.append("false_equation")
        elif sentence.canonical() not in shown:
            faults.append("not_in_picture")
        elif sentence.canonical() in seen:
            faults.append("repeat")
        else:
            seen.add(sentence.canonical())
            good.append(sentence)
            faults.append("")
    return faults, good


def check_equation_from_picture(p: EquationPictureParams, response: object) -> Verdict:
    judged = _judge(p, response)
    if judged is None:
        return Verdict(False, 0.0, "invalid_value")
    faults, good = judged
    want = required(p)
    add = sum(not s.subtracts for s in good)
    sub = len(good) - add
    asked = max(want.min, want.add + want.sub, 1)
    met = max(min(len(good), want.min), min(add, want.add) + min(sub, want.sub))
    score = met / asked
    wrong = [f for f in faults if f]
    if wrong:
        return Verdict(False, min(score, (asked - 1) / asked), wrong[0])
    if add < want.add or sub < want.sub or len(good) < want.min:
        return Verdict(False, score, "incomplete")
    return Verdict(True, 1.0)


def slot_feedback(p: EquationPictureParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    """A status and a sentence for each slot, for the board's `item_statuses` and `item_messages`."""
    judged = _judge(p, response)
    if judged is None:
        return [(None, "")] * len(p.slots)
    return [(None, "") if f is None else ("correct", "") if f == "" else ("wrong", MESSAGES[f]) for f in judged[0]]


def accepts(p: EquationPictureParams, response: object) -> bool:
    return check_equation_from_picture(p, response).correct


def _tokens(sentence: Sentence) -> list[str]:
    def side(s: Side) -> list[str]:
        out = [str(s.terms[0])]
        for sign, term in zip(s.signs, s.terms[1:], strict=True):
            out += ["+" if sign == "+" else MINUS, str(term)]
        return out

    return [*side(sentence.left), "=", *side(sentence.right)]


def example(p: EquationPictureParams) -> dict[str, list[list[str]]]:
    """A response meeting `require`, each sentence put in a slot it fits (when the slots allow it)."""
    want = required(p)
    worked = _worked(p)
    pool = [s for k, s in sorted(all_sentences(p).items()) if k not in worked]
    if p.mode == "change":  # the model answer takes away what is crossed out, not what is left
        gone = next(g.count for g in p.scene if g.id == p.removed)
        pool.sort(key=lambda s: not (s.subtracts and _tokens(s)[2] == str(gone)))
    options: list[list[tuple[Sentence, list[str]]]] = []
    for slot in p.slots:
        fitting: list[tuple[Sentence, list[str]]] = []
        for sentence in pool if "_" in slot.template else []:
            for spelling in (sentence, Sentence(sentence.right, sentence.left)):
                if _fits(slot.template, _tokens(spelling)):
                    fitting.append((sentence, _tokens(spelling)))
                    break
        options.append(fitting)
    # The fussiest slots first, backtracking, so a free slot never keeps the only fact a fixed slot can hold.
    order = sorted(range(len(p.slots)), key=lambda i: len(options[i]))
    best: tuple[int, list[list[str]]] = (-1, [[] for _ in p.slots])
    out: list[list[str]] = [[] for _ in p.slots]
    used: set[str] = set()
    budget = 20_000
    goal = want.add + want.sub if want.add + want.sub > want.min else want.min

    def walk(depth: int, add: int, sub: int) -> bool:
        nonlocal best, budget
        budget -= 1
        met = max(min(add + sub, want.min), min(add, want.add) + min(sub, want.sub))
        if met > best[0]:
            best = (met, [list(s) for s in out])
        if add >= want.add and sub >= want.sub and add + sub >= want.min:
            best = (goal, [list(s) for s in out])
            return True
        if depth == len(order) or budget <= 0:
            return False
        i = order[depth]
        ranked = sorted(options[i], key=lambda o: not (sub < want.sub if o[0].subtracts else add < want.add))
        for sentence, tokens in ranked:
            key = sentence.canonical()
            if key in used:
                continue
            used.add(key)
            out[i] = tokens
            done = walk(depth + 1, add + (not sentence.subtracts), sub + sentence.subtracts)
            used.discard(key)
            out[i] = []
            if done:
                return True
        return walk(depth + 1, add, sub)

    walk(0, 0, 0)
    return {"sentences": best[1]}


def _false_response(p: EquationPictureParams, good: list[list[str]]) -> dict[str, Any] | None:
    """A good response with one blank number changed so it is untrue; printed tiles stay as they are."""
    for i, (slot, tokens) in enumerate(zip(p.slots, good, strict=True)):
        for at, token in enumerate(tokens):
            printed = not all(t == "_" for t in slot.template) and slot.template[at] != "_"
            if printed or not token.isdigit():
                continue
            changed = [*tokens[:at], str(int(token) + 1), *tokens[at + 1 :]]
            response = {"sentences": [changed if j == i else s for j, s in enumerate(good)]}
            if check_equation_from_picture(p, response).reason == "false_equation":
                return response
    return None


# ---------------------------------------------------------------- drawing


def _draw(p: EquationPictureParams) -> scenes.Scene:
    """One row per group (two when over ten); removed items are struck through. A take-away is one set counted on in
    the same rows, so the crossed-out things read as part of what there was, not as a second set beside it."""
    nodes: list[dict[str, Any]] = []
    line = 0
    placed = 0
    joined = p.mode == "change"
    for g, group in enumerate(p.scene):
        attrs = group.attrs or {}
        for i in range(group.count):
            row, col = divmod(placed + i if joined else i, 10)
            at = (68 + 96 * col, 68 + 96 * (line + row) + (0 if joined else 24 * g))
            node: dict[str, Any] = {"id": f"{group.id}-{i + 1}", "at": at, "size": 80}
            if "pence" in attrs:
                node |= {"type": "coin", "props": {"pence": attrs["pence"]}}
            else:
                props: dict[str, Any] = {"kind": group.kind}
                if "colour" in attrs:
                    props["colour"] = attrs["colour"]
                node |= {"type": "object", "props": props}
            nodes.append(node)
            if group.id == p.removed:
                nodes.append(
                    {
                        "id": f"{group.id}-{i + 1}-cross",
                        "type": "line",
                        "at": at,
                        "props": {"from": [at[0] - 40, at[1] + 40], "to": [at[0] + 40, at[1] - 40]},
                    }
                )
        if joined:
            placed += group.count
        else:
            line += max(1, -(-group.count // 10))
    if joined:
        line = max(1, -(-placed // 10))
    height = max(240, 40 + 96 * line + (0 if joined else 24 * len(p.scene)))
    return scenes.Scene.model_validate({"viewBox": (1000, height), "nodes": nodes})


def _alt(p: EquationPictureParams) -> str:
    """Words for the picture, saying what is in it and what is crossed out but never how many."""
    kinds: list[str] = []
    for group in p.scene:
        name = " ".join(x for x in (str((group.attrs or {}).get("colour", "")), group.kind) if x)
        kinds.append(f"crossed out {name} items" if group.id == p.removed else f"{name} items")
    return "A group of " + ", then a group of ".join(kinds)


def _tiles(p: EquationPictureParams) -> list[str]:
    """The usual tiles, plus any larger number an accepted or printed sentence of this picture needs."""
    needed = {int(t) for s in all_sentences(p).values() for t in _tokens(s) if t.isdigit()}
    needed |= {int(t) for slot in p.slots for t in slot.template if t.isdigit()}
    extra = sorted(n for n in needed if str(n) not in TILES)
    numbers = [t for t in TILES if t.isdigit()] + [str(n) for n in extra]
    return [*numbers, *(t for t in TILES if not t.isdigit()), *p.symbols]


def build_stimulus(p: EquationPictureParams) -> dict[str, Any]:
    scene = _draw(p)
    return {
        "kind": "equation_from_picture",
        "mode": p.mode,
        "scene": scene.to_dict(),
        "alt": _alt(p),
        "slots": [{"template": [MINUS if t == "-" else t for t in s.template]} for s in p.slots],
        "tiles": _tiles(p),
        "instruction": p.instruction,
    }


# ---------------------------------------------------------------- generator


class EquationGeneratorParams(PooledParams, _Frozen):
    mode: Mode | Literal["any"] = "any"
    max_total: Literal[10, 20] = 10
    item: EquationPictureParams | None = None
    # A sheet of the pupil's own statements (MEP equation-composer), in place of `item`.
    compose: ComposerParams | None = None
    # Version 2: × ÷, brackets, remainders and rules (MEP times-divide-composer), in place of `item`.
    times: TimesParams | None = None
    # Lines listed as tiles (MEP equation-composer), in place of `item`.
    stated: StatedParams | None = None


_KINDS = ("apple", "ball", "boat", "car", "duck", "egg", "fish", "flower", "leaf", "star", "sweet", "tree")


def _free(n: int) -> list[dict[str, Any]]:
    return [{"template": ["_"] * 5} for _ in range(n)]


def _make(mode: Mode, max_total: int, rng: random.Random) -> EquationPictureParams:
    kind = rng.choice(_KINDS)
    data: dict[str, Any]
    if mode == "change":
        whole = rng.randint(4, min(15, max_total))
        r = rng.randint(1, whole - 1)
        data = {
            "scene": [{"id": "left", "kind": kind, "count": whole - r}, {"id": "gone", "kind": kind, "count": r}],
            "removed": "gone",
            "slots": [{"template": ["_", MINUS, "_", "=", "_"]}],
        }
    elif mode == "open":
        counts = [rng.randint(1, max_total // 3) for _ in range(3)]
        data = {
            "scene": [
                {"id": i, "kind": k, "count": c} for i, k, c in zip("abc", rng.sample(_KINDS, 3), counts, strict=True)
            ],
            "partitions": [[["a", "b"], ["c"]], [["a"], ["b", "c"]]],
            "slots": _free(2),
        }
    else:
        while True:
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            if a + b <= max_total and (mode != "family" or (a != b and a and b)):
                break
        data = {
            "scene": [
                {"id": "r", "kind": kind, "count": a, "attrs": {"colour": "red"}},
                {"id": "b", "kind": kind, "count": b, "attrs": {"colour": "blue"}},
            ],
            "partitions": [[["r"], ["b"]]],
            "slots": _free(4) if mode == "family" else [{"template": ["_", "+", "_", "=", "_"]}],
        }
    if mode == "family":
        data["instruction"] = "Write the number family for the picture."
    return EquationPictureParams.model_validate({"mode": mode, **data})


def _item(key: Mapping[str, Any]) -> EquationPictureParams:
    return EquationPictureParams.model_validate(key["item"])


class EquationFromPictureGenerator:
    """Native generator for `strata.maths.equation_from_picture@1`; `params.item` plays an authored picture."""

    ref = "strata.maths.equation_from_picture"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return EquationGeneratorParams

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
        p = cast("EquationGeneratorParams", params)
        if p.compose is not None:
            return self._composed(p.compose, wording, rng)
        if p.times is not None:
            return self._times(p.times, wording)
        if p.stated is not None:
            return self._stated(p.stated, wording)
        item = p.item
        if item is None:
            modes: tuple[Mode, ...] = ("fixed", "family", "open", "change")
            item = _make(p.mode if p.mode != "any" else rng.choice(modes), p.max_total, rng)
        prompt = format_text(wording.prompt, literal(item.instruction), {})
        solution = example(item)
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer="; ".join(" ".join(s) for s in solution["sentences"] if s),
            stimulus=build_stimulus(item),
            key={"item": item.model_dump(mode="json")},
        )

    def _composed(self, item: ComposerParams, wording: Wording, rng: random.Random) -> BuiltRound:
        prompt = format_text(wording.prompt, literal(item.instruction), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer="; ".join(" ".join(s) for s in example_composer(item)["sentences"] if s),
            stimulus=composer_stimulus(item, rng),
            key={"compose": item.model_dump(mode="json")},
        )

    def _times(self, item: TimesParams, wording: Wording) -> BuiltRound:
        prompt = format_text(wording.prompt, literal(item.instruction), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=None,
            stimulus=times_stimulus(item) | {"instruction": prompt},
            key={"times": item.model_dump(mode="json", by_alias=True)},
        )

    def _stated(self, item: StatedParams, wording: Wording) -> BuiltRound:
        prompt = format_text(wording.prompt, literal(item.instruction), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=None,
            stimulus=stated_stimulus(item) | {"instruction": prompt},
            key={"stated": item.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        if "times" in key:
            return check_times(TimesParams.model_validate(key["times"]), response)
        if "stated" in key:
            return check_stated(StatedParams.model_validate(key["stated"]), response)
        if "compose" in key:
            return check_composer(ComposerParams.model_validate(key["compose"]), response)
        return check_equation_from_picture(_item(key), response)

    def item_feedback(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> ItemFeedback:
        """A mark and a sentence for each slot."""
        if "times" in key:
            slots = times_feedback(TimesParams.model_validate(key["times"]), response)
        elif "stated" in key:
            slots = stated_feedback(StatedParams.model_validate(key["stated"]), response)
        elif "compose" in key:
            slots = composer_feedback(ComposerParams.model_validate(key["compose"]), response)
        else:
            slots = slot_feedback(_item(key), response)
        return ItemFeedback(tuple(s for s, _ in slots), tuple(m or None for _, m in slots))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        if "times" in key:
            question = TimesParams.model_validate(key["times"])
            empty: dict[str, Any] = {"columns": []} if question.task == "table" else {"lines": []}
            if question.colour_first is not None:
                empty["events"] = []
            reason = "not_coloured" if question.colour_first is not None else "incomplete"
            return SampleResponses(
                valid=(example_times(question),),
                invalid=({"lines": "2+3=5", "columns": "x"}, {"lines": [[1]], "columns": [1]}),
                # A question that asks for nothing accepts an empty sheet, so it is no trap there.
                traps=() if check_times(question, empty).correct else (TrapResponse(empty, reason),),
            )
        if "stated" in key:
            stated = StatedParams.model_validate(key["stated"])
            return SampleResponses(
                valid=(example_stated(stated),),
                invalid=({"sentences": "2+3=5"},),
                traps=(TrapResponse(response={"sentences": []}, misconception="incomplete"),),
            )
        if "compose" in key:
            sheet = ComposerParams.model_validate(key["compose"])
            return SampleResponses(
                valid=(example_composer(sheet),),
                invalid=({"sentences": "2+3=5"},),
                traps=(TrapResponse(response={"sentences": []}, misconception="incomplete"),),
            )
        item = _item(key)
        good = example(item)
        traps = [TrapResponse(response={"sentences": []}, misconception="incomplete")]
        false = _false_response(item, good["sentences"])
        if false is not None:
            traps.append(TrapResponse(response=false, misconception="false_equation"))
        return SampleResponses(
            valid=(good,),
            invalid=({"sentences": "2+3=5"}, {"sentences": [["=", "="]]}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        if "times" in key:
            question = TimesParams.model_validate(key["times"])
            problems = [] if check_times(question, example_times(question)).correct else ["No response passes."]
            if {"accept", "structures", "require", "rule", "open"} & set(built.stimulus):
                problems.append("Stimulus must not leak the key.")
            return problems
        if "stated" in key:
            stated = StatedParams.model_validate(key["stated"])
            problems = [] if check_stated(stated, example_stated(stated)).correct else ["No response passes."]
            if {"accept", "require", "original"} & set(built.stimulus):
                problems.append("Stimulus must not leak the key.")
            return problems
        if "compose" in key:
            sheet = ComposerParams.model_validate(key["compose"])
            problems = [] if check_composer(sheet, example_composer(sheet)).correct else ["No response passes."]
            if {"sentences", "partitions", "removed", "facts", "group_by"} & set(built.stimulus):
                problems.append("Stimulus must not leak the key.")
            return problems
        item = _item(key)
        issues = scenes.check_alt(scenes.Scene.model_validate(built.stimulus["scene"]), built.stimulus["alt"], ())
        issues += scenes.layout_problems(scenes.Scene.model_validate(built.stimulus["scene"]))
        if not accepts(item, example(item)):
            issues.append("No response meets the requirement.")
        if {"sentences", "partitions", "removed", "symbols"} & set(built.stimulus):
            issues.append("Stimulus must not leak the key.")
        return issues
