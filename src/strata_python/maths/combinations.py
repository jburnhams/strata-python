"""`strata.maths.combinations@1` (MEP tables-and-combinations spec): keep different ways of sharing objects, picking
pieces to a total, paying with coins or splitting cards into equal sums, or write long take-away chains.

How many ways there are is worked out here and never sent to the browser."""

from __future__ import annotations

import itertools
import random
from collections.abc import Hashable, Iterator, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = ["CombinationsGenerator", "CombinationsParams", "check_combinations", "example_combinations", "ways"]

Kind = Literal["share", "pick", "coins", "split", "chain"]
_MINUS = ("\u2212", "-", "\u2013")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Thing(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    value: int | None = Field(default=None, ge=0, le=100)
    colour: str | None = Field(default=None, max_length=20)
    art: str = Field(default="ball", max_length=20)  # "domino": two tiles of one total are different pieces


class Group(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{1,20}$")
    label: str = Field(min_length=1, max_length=40)


class CombinationsParams(_Frozen):
    """One stated question."""

    kind: Kind
    items: tuple[Thing, ...] = Field(default=(), max_length=30)
    groups: tuple[Group, ...] = Field(default=(), max_length=3)
    target: int | None = Field(default=None, ge=1, le=100)
    coins: tuple[Literal[1, 2, 5, 10], ...] = Field(default=(), max_length=4)
    allow_impossible: bool = False
    empty_group: bool = True
    require: int = Field(default=1, ge=1, le=10)
    ordered_groups: bool | None = None  # default: true for share (Ann and Bob differ), false for split
    step: int | None = Field(default=None, ge=1, le=20)
    starts: tuple[int, ...] = Field(default=(), max_length=8)
    direction: Literal["down", "up"] = "down"
    given: tuple[dict[str, tuple[str, ...]] | tuple[str | int, ...], ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def _check(self) -> CombinationsParams:
        if self.kind == "chain":
            if self.step is None or not self.starts or self.items or self.groups:
                raise ValueError("a chain has a step and starts")
            if any(not self.step <= s <= 100 for s in self.starts):
                raise ValueError("every start allows at least one step, up to 100")
            return self
        if self.kind == "coins":
            if self.target is None or not self.coins or len(set(self.coins)) != len(self.coins):
                raise ValueError("coins need a target and different coins")
        else:
            if len(self.items) < 2 or len({i.id for i in self.items}) != len(self.items):
                raise ValueError("items need their own ids")
            if self.kind in ("pick", "split") and any(i.value is None for i in self.items):
                raise ValueError("every item needs a value")
            if self.kind == "pick" and self.target is None:
                raise ValueError("pick needs a target")
            if self.kind in ("share", "split") and (
                len(self.groups) < 2 or len({g.id for g in self.groups}) != len(self.groups)
            ):
                raise ValueError("groups need their own ids")
        if any(_way(self, _as_response(w)) is None for w in self.given):
            raise ValueError("a given way must be a right one")
        if not ways(self, len(self.given) + 1) and not self.allow_impossible:
            raise ValueError("there is no way to do this")
        if ways(self, 1) and len(ways(self, len(self.given) + 1)) <= len(self.given):
            raise ValueError("the given ways leave none to find")
        return self


def _as_response(way: object) -> object:
    """A way as params hold it (tuples) in the shape a response uses (lists)."""
    if isinstance(way, Mapping):
        return {k: list(cast("Sequence[str]", v)) for k, v in cast("Mapping[str, object]", way).items()}
    return list(cast("Sequence[object]", way))


def _ordered(q: CombinationsParams) -> bool:
    return q.kind == "share" if q.ordered_groups is None else q.ordered_groups


def _grouped(q: CombinationsParams, groups: Sequence[frozenset[str]]) -> Hashable:
    if _ordered(q):
        return tuple(groups)
    return frozenset((g, groups.count(g)) for g in groups)


def _values(q: CombinationsParams) -> dict[str, int]:
    return {i.id: i.value or 0 for i in q.items}


def _way(q: CombinationsParams, raw: object) -> Hashable | None:
    """What makes this way the same as another, or None when it is not a right way."""
    if q.kind in ("share", "split"):
        by_group = as_map(raw, 3)
        if by_group is None or set(by_group) - {g.id for g in q.groups}:
            return None
        groups: list[list[object]] = []
        for g in q.groups:
            members = as_list(by_group.get(g.id, []))
            if members is None:
                return None
            groups.append(members)
        everything = [m for g in groups for m in g]
        if not all(isinstance(m, str) for m in everything):
            return None
        if sorted(cast("list[str]", everything)) != sorted(i.id for i in q.items):
            return None
        sets = [frozenset(cast("list[str]", g)) for g in groups]
        if (q.kind == "split" or not q.empty_group) and not all(sets):
            return None
        if q.kind == "split":
            values = _values(q)
            if len({sum(values[m] for m in s) for s in sets}) != 1:
                return None
        return _grouped(q, sets)
    picked = as_list(raw, 100)
    if not picked:
        return None
    if q.kind == "coins":
        if not all(type(c) is int and c in q.coins for c in picked):
            return None
        coins = cast("list[int]", picked)
        return tuple(sorted(coins)) if sum(coins) == q.target else None
    values = _values(q)
    if not all(isinstance(m, str) and m in values for m in picked):
        return None
    ids = cast("list[str]", picked)
    if len(set(ids)) != len(ids) or sum(values[m] for m in ids) != q.target:
        return None
    return _identity(q, ids)


def _identity(q: CombinationsParams, ids: Sequence[str]) -> Hashable:
    if any(i.art == "domino" for i in q.items):
        return frozenset(ids)
    values = _values(q)
    return tuple(sorted(values[m] for m in ids))


def _coin_ways(q: CombinationsParams, rest: int, coins: Sequence[int]) -> Iterator[list[int]]:
    if rest == 0:
        yield []
    for at, coin in enumerate(coins):
        if coin <= rest:
            for more in _coin_ways(q, rest - coin, coins[at:]):
                yield [coin, *more]


def _subsets(items: Sequence[Thing], rest: int, alike: bool = False) -> Iterator[list[str]]:
    """Every set of items summing to `rest`, skipping branches that cannot reach it.

    With `alike`, items of one value stand for each other, so each set of values comes once: thirty ones would
    otherwise give a hundred million sets that all count as the same way."""
    if alike:
        items = sorted(items, key=lambda i: i.value or 0)
    reach: list[set[int]] = [{0}]
    for thing in reversed(items):
        reach.append(reach[-1] | {s + (thing.value or 0) for s in reach[-1]})
    reach.reverse()

    def walk(at: int, left: int) -> Iterator[list[str]]:
        if left not in reach[at]:
            return
        if at == len(items):
            yield []
            return
        value = items[at].value or 0
        if value <= left:
            for more in walk(at + 1, left - value):
                yield [items[at].id, *more]
        after = at + 1
        while alike and after < len(items) and (items[after].value or 0) == value:
            after += 1
        yield from walk(after, left)

    yield from walk(0, rest)


def _candidates(q: CombinationsParams) -> Iterator[object]:
    if q.kind == "coins":
        yield from _coin_ways(q, q.target or 0, sorted(q.coins, reverse=True))
    elif q.kind == "pick":
        alike = not any(i.art == "domino" for i in q.items)
        yield from (s for s in _subsets(q.items, q.target or 0, alike) if s)
    elif q.kind == "split":
        total = sum(_values(q).values())
        share, over = divmod(total, len(q.groups))
        if over:
            return
        for first in _subsets(q.items, share):
            rest = [i for i in q.items if i.id not in first]
            others: Iterator[list[list[str]]]
            if len(q.groups) == 2:
                others = iter([[[i.id for i in rest]]])
            else:
                others = ([second, [i.id for i in rest if i.id not in second]] for second in _subsets(rest, share))
            for tail in others:
                yield {g.id: m for g, m in zip(q.groups, [first, *tail], strict=True)}
    else:
        # Sharing always has many ways, so the first few are found long before the product runs out.
        for where in itertools.product(range(len(q.groups)), repeat=len(q.items)):
            yield {g.id: [i.id for i, w in zip(q.items, where, strict=True) if w == n] for n, g in enumerate(q.groups)}


def ways(q: CombinationsParams, limit: int) -> list[object]:
    """Up to `limit` different right ways, as responses would write them."""
    found: dict[Hashable, object] = {}
    for candidate in _candidates(q):
        key = _way(q, candidate)
        if key is not None and key not in found:
            found[key] = candidate
            if len(found) >= limit:
                break
    return list(found.values())


def _wanted(q: CombinationsParams) -> tuple[int, list[object]]:
    """How many ways to ask for (never more than exist) and that many, leaving the printed ones out."""
    printed = {_way(q, _as_response(w)) for w in q.given}
    spare = [w for w in ways(q, q.require + len(printed)) if _way(q, w) not in printed]
    return min(q.require, len(spare)), spare[: q.require]


def _chain(q: CombinationsParams, start: int) -> list[str]:
    step = q.step or 1
    count, rest = divmod(start, step)
    if q.direction == "down":
        return [str(start), *["\u2212", str(step)] * count, "=", str(rest)]
    parts = [step] * count + ([rest] if rest else [])
    return [str(start), "=", str(parts[0]), *[t for p in parts[1:] for t in ("+", str(p))]]


def _chain_ok(q: CombinationsParams, start: int, raw: object) -> bool:
    tokens = as_list(raw, 250)
    if tokens is None:
        return False
    return ["\u2212" if t in _MINUS else t for t in tokens] == _chain(q, start)


def check_combinations(q: CombinationsParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    if q.kind == "chain":
        chains = as_list(response.get("chains"), 8)
        if chains is None:
            return BAD
        if not any(chains):
            return Verdict(False, 0.0, "empty")
        good = sum(_chain_ok(q, s, chains[i] if i < len(chains) else None) for i, s in enumerate(q.starts))
        done = good == len(q.starts) and len(chains) == len(q.starts)
        return Verdict(done, good / len(q.starts), None if done else "wrong_chain")
    kept = as_list(response.get("ways", []), 60)
    impossible = response.get("impossible", False)
    if kept is None or not isinstance(impossible, bool):
        return BAD
    if impossible:
        if not q.allow_impossible:
            return BAD
        right = not ways(q, 1) and not kept
        return Verdict(right, float(right), None if right else "possible")
    if not kept:
        return Verdict(False, 0.0, "empty")
    keys = [_way(q, w) for w in kept]
    wanted, _ = _wanted(q)
    printed = {_way(q, _as_response(w)) for w in q.given}
    distinct = {k for k in keys if k is not None} - printed
    score = min(1.0, len(distinct) / wanted) if wanted else 0.0
    if None in keys:
        return Verdict(False, score, "wrong_way")
    return Verdict(True, 1.0) if len(distinct) >= wanted > 0 else Verdict(False, score, "too_few")


def example_combinations(q: CombinationsParams) -> dict[str, Any]:
    """A correct response."""
    if q.kind == "chain":
        return {"chains": [_chain(q, s) for s in q.starts]}
    _, found = _wanted(q)
    return {"ways": found, "impossible": not found}


def _prompt(q: CombinationsParams) -> str:
    if q.kind == "chain":
        sign = "Take away" if q.direction == "down" else "Make each number by adding"
        return f"{sign} {q.step} as many times as you can."
    how = f"{q.require} different ways" if q.require > 1 and _wanted(q)[0] == q.require else "a way"
    if q.require > 1 and how == "a way":
        how = "different ways"
    ask = {
        "share": f"Find {how} to share the things.",
        "pick": f"Find {how} to make {q.target}.",
        "coins": f"Find {how} to pay {q.target}p.",
        "split": "Split the cards into groups with the same total.",
    }[q.kind]
    return ask


def _made(rng: random.Random, kind: Kind | None) -> CombinationsParams:
    kind = kind or rng.choice(("share", "pick", "coins", "split", "chain"))
    if kind == "chain":
        step = rng.randint(2, 3)
        starts = sorted(rng.sample(range(step, 13), 3))
        return CombinationsParams(kind=kind, step=step, starts=tuple(starts), direction=rng.choice(("down", "up")))
    if kind == "coins":
        return CombinationsParams(kind=kind, target=rng.randint(6, 20), coins=(1, 2, 5, 10), require=3)
    groups = (Group(id="A", label="Ann"), Group(id="B", label="Bob"))
    if kind == "share":
        items = tuple(Thing(id=c, colour=c) for c in ("red", "green", "blue"))
        return CombinationsParams(kind=kind, items=items, groups=groups, require=3)
    cards = tuple(Thing(id=f"c{n}", value=n, art="card") for n in range(1, rng.randint(4, 8) + 1))
    if kind == "split":
        groups = (Group(id="A", label="Group 1"), Group(id="B", label="Group 2"))
        return CombinationsParams(kind=kind, items=cards, groups=groups, allow_impossible=True)
    return CombinationsParams(kind=kind, items=cards, target=rng.randint(5, 9))


class CombinationsGeneratorParams(PooledParams, _Frozen):
    kind: Kind | None = None
    spec: CombinationsParams | None = None


class CombinationsGenerator(PictureFamily[CombinationsParams]):
    """Native generator for `strata.maths.combinations@1`."""

    ref = "strata.maths.combinations"
    question_model = CombinationsParams
    params_model = CombinationsGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> CombinationsParams:
        p = cast("CombinationsGeneratorParams", params)
        return p.spec or _made(rng, p.kind)

    def stimulus(self, q: CombinationsParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "combinations", "way": q.kind, "prompt": _prompt(q)}
        if q.kind == "chain":
            # The number of boxes would give the length away, so a row is only its start and first sign.
            sign = "\u2212" if q.direction == "down" else "="
            return out | {"direction": q.direction, "rows": [{"start": s, "sign": sign} for s in q.starts]}
        if q.kind == "coins":
            out |= {"coins": list(q.coins), "target": q.target}
        else:
            out["items"] = [i.model_dump(mode="json", exclude_none=True) for i in q.items]
        if q.kind in ("share", "split"):
            out["groups"] = [g.model_dump(mode="json") for g in q.groups]
        if q.kind == "pick":
            out["target"] = q.target
        return out | {
            "allow_impossible": q.allow_impossible,
            "given": [_as_response(w) for w in q.given],
        }

    def example(self, q: CombinationsParams) -> dict[str, Any]:
        return example_combinations(q)

    def judge(self, q: CombinationsParams, response: Mapping[str, object]) -> Verdict:
        return check_combinations(q, response)

    def traps(self, q: CombinationsParams) -> list[tuple[dict[str, Any], str]]:
        if q.kind == "chain":
            short = [c[:-4] + c[-2:] if len(c) > 5 else c[:-1] for c in example_combinations(q)["chains"]]
            return [({"chains": short}, "wrong_chain")]
        if not ways(q, 1):
            nothing: object = [] if q.kind in ("coins", "pick") else {}
            return [({"ways": [nothing]}, "wrong_way")]
        return [({"ways": [[] if q.kind in ("coins", "pick") else {}]}, "wrong_way")]
