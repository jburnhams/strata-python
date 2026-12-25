"""`strata.maths.own_sort@1` (MEP `sort-by-own-rule`): sort cards into unlabelled boxes by any one of several
authored rules, and then perhaps by a different one.

Which rules there are is never sent to the browser, and a partition no rule makes is `unknown_rule`, never "wrong":
it may be a sensible rule that nobody wrote down."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_list
from strata_python.templates.pool import PooledParams

__all__ = ["OwnSortGenerator", "OwnSortParams", "check_own_sort", "example_own_sort", "matched_rules"]

Partition = frozenset[frozenset[str]]
_MESSAGES = {
    "unsorted": "Put every card in a box.",
    "unknown_rule": "I can't see the rule. Is every card in a box like the others in it?",
    "not_a_sort": "Use more than one box, and put like cards together.",
    "same_again": "That is the same way as before. Sort them another way.",
    "too_few": "Now sort them another way.",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Card(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    value: int | None = Field(default=None, ge=0, le=1000)
    art: str | None = Field(default=None, max_length=40)
    attrs: dict[str, str | int] = Field(default_factory=dict[str, str | int], max_length=12)


class Rule(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,30}$")
    attr: str = Field(min_length=1, max_length=20)  # an attribute, or `parity`, `digits`, `over:N` from the value
    map: dict[str, str] | None = Field(default=None, max_length=20)  # value to class; "*" takes all the others
    empty_box: bool = False  # this two-class rule may leave a third box empty


def _class_of(card: Card, rule: Rule) -> str | None:
    value: str | int | None = card.attrs.get(rule.attr)
    if value is None and card.value is not None:
        if rule.attr == "parity":
            value = "odd" if card.value % 2 else "even"
        elif rule.attr == "digits":
            value = len(str(card.value))
        elif rule.attr.startswith("over:") and rule.attr[5:].isdigit():
            value = "over" if card.value > int(rule.attr[5:]) else "not_over"
    if value is None:
        return None
    if rule.map is None:
        return str(value)
    return rule.map.get(str(value), rule.map.get("*"))


def _partition(cards: tuple[Card, ...], rule: Rule) -> Partition | None:
    classes: dict[str, set[str]] = {}
    for card in cards:
        key = _class_of(card, rule)
        if key is None:
            return None
        classes.setdefault(key, set()).add(card.id)
    return frozenset(frozenset(c) for c in classes.values())


class OwnSortParams(_Frozen):
    cards: tuple[Card, ...] = Field(min_length=4, max_length=16)
    boxes: int = Field(ge=2, le=3)
    rules: tuple[Rule, ...] = Field(min_length=1, max_length=8)
    ways: int = Field(default=1, ge=1, le=2)

    @model_validator(mode="after")
    def _check(self) -> OwnSortParams:
        if len({c.id for c in self.cards}) != len(self.cards) or len({r.id for r in self.rules}) != len(self.rules):
            raise ValueError("cards and rules need their own ids")
        for rule in self.rules:
            made = _partition(self.cards, rule)
            if made is None or not 2 <= len(made) <= self.boxes:
                raise ValueError(f"rule {rule.id} must put every card into one of 2 to {self.boxes} classes")
            if len(made) < self.boxes and not rule.empty_box:
                raise ValueError(f"rule {rule.id} leaves a box empty: say empty_box")
        if len(set(_partitions(self).values())) < self.ways:
            raise ValueError("there are not that many different sorts")
        return self


def _partitions(q: OwnSortParams) -> dict[str, Partition]:
    return {r.id: cast("Partition", _partition(q.cards, r)) for r in q.rules}


def _read(q: OwnSortParams, raw: object) -> list[Partition] | str:
    """Each sort as a partition, or why it cannot be read."""
    sorts = as_list(raw, 2)
    if sorts is None:
        return "invalid_value"
    known = sorted(c.id for c in q.cards)
    out: list[Partition] = []
    for sort in sorts:
        boxes = as_list(sort, q.boxes)
        if boxes is None:
            return "invalid_value"
        groups: list[list[str]] = []
        for box in boxes:
            members = as_list(box, len(q.cards))
            if members is None or not all(isinstance(m, str) and m in known for m in members):
                return "invalid_value"
            groups.append(cast("list[str]", members))
        if sorted(m for g in groups for m in g) != known:
            return "unsorted"
        out.append(frozenset(frozenset(g) for g in groups if g))
    return out


def matched_rules(q: OwnSortParams, response: Mapping[str, object]) -> list[str]:
    """The first authored rule behind each sort, for reading aloud once the answer is right."""
    read = _read(q, response.get("sorts"))
    if isinstance(read, str):
        return []
    rules = _partitions(q)
    return [next(r for r, made in rules.items() if made == sort) for sort in read if sort in rules.values()]


def check_own_sort(q: OwnSortParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    read = _read(q, response.get("sorts"))
    if isinstance(read, str):
        return BAD if read == "invalid_value" else Verdict(False, 0.0, read)
    if not read:
        return Verdict(False, 0.0, "empty")
    made = set(_partitions(q).values())
    for sort in read:
        if len(sort) < 2:
            return Verdict(False, 0.0, "not_a_sort")
        if sort not in made:
            return Verdict(False, 0.0, "unknown_rule")
    different = len(set(read))
    score = min(1.0, different / q.ways)
    if different < len(read):
        return Verdict(False, score, "same_again")
    return Verdict(True, 1.0) if different >= q.ways else Verdict(False, score, "too_few")


def _boxes(q: OwnSortParams, made: Partition) -> list[list[str]]:
    boxes = sorted(sorted(c) for c in made)
    return boxes + [[] for _ in range(q.boxes - len(boxes))]


def example_own_sort(q: OwnSortParams) -> dict[str, Any]:
    different = list(dict.fromkeys(_partitions(q).values()))
    return {"sorts": [_boxes(q, m) for m in different[: q.ways]]}


def own_sort_feedback(q: OwnSortParams, response: Mapping[str, object]) -> str | None:
    """The sentence for a wrong sort; no card is ever pointed out."""
    reason = check_own_sort(q, response).reason
    return None if reason is None else _MESSAGES.get(reason, "Look again.")


def _made(rng: random.Random, per_group: int = 2, ways: int | None = None) -> OwnSortParams:
    """Different numbers, `per_group` of each of odd and even, one digit and two, so the two rules sort them
    differently."""
    values = [*rng.sample((1, 3, 5, 7, 9), per_group), *rng.sample((2, 4, 6, 8), per_group)]
    values += [*rng.sample((11, 13, 15, 17, 19), per_group), *rng.sample((10, 12, 14, 16, 18, 20), per_group)]
    rng.shuffle(values)
    return OwnSortParams(
        cards=tuple(Card(id=f"c{v}", value=v) for v in values),
        boxes=2,
        rules=(Rule(id="parity", attr="parity"), Rule(id="digits", attr="digits")),
        ways=rng.choice((1, 2)) if ways is None else ways,
    )


class OwnSortGeneratorParams(PooledParams, _Frozen):
    """Without `spec` the number cards are drawn: four times `per_group` of them."""

    spec: OwnSortParams | None = None
    per_group: int = Field(default=2, ge=1, le=4)
    ways: int | None = Field(default=None, ge=1, le=2)  # unset: one or two, drawn


class OwnSortGenerator(PictureFamily[OwnSortParams]):
    """Native generator for `strata.maths.own_sort@1`."""

    ref = "strata.maths.own_sort"
    question_model = OwnSortParams
    params_model = OwnSortGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> OwnSortParams:
        p = cast("OwnSortGeneratorParams", params)
        return p.spec or _made(rng, p.per_group, p.ways)

    def stimulus(self, q: OwnSortParams, rng: random.Random) -> dict[str, Any]:
        cards = [c.model_dump(mode="json", exclude_none=True, exclude={"attrs"}) for c in q.cards]
        rng.shuffle(cards)
        again = " Then sort them a different way." if q.ways == 2 else ""
        return {
            "kind": "own_sort",
            "cards": cards,
            "boxes": q.boxes,
            "ways": q.ways,
            "prompt": f"Sort the cards into groups. You choose the rule.{again}",
        }

    def example(self, q: OwnSortParams) -> dict[str, Any]:
        return example_own_sort(q)

    def judge(self, q: OwnSortParams, response: Mapping[str, object]) -> Verdict:
        return check_own_sort(q, response)

    def traps(self, q: OwnSortParams) -> list[tuple[dict[str, Any], str]]:
        everything = [[c.id for c in q.cards], *[[] for _ in range(q.boxes - 1)]]
        return [({"sorts": [everything]}, "not_a_sort")]
