"""`strata.maths.coin_model@1`: group, total, add, move, split and share coins (MEP spec `family-coin-model`).

All amounts are whole pence. Eight tasks, each with many right answers, so every one is judged by its rule, never
against a stored answer. Coins are pictured; no total is printed.

Decisions where the spec leaves room:
- `match` answers `{"groups": [[holder ids]]}`: each group holds every holder of one value; a value held by one holder
  may be left out. Holders for drawn sums or bars carry an authored `value` and `label`.
- `split` takes `rows` of `{target}` to fix each pile's value; an empty pile is allowed.
- `share` caps the target at 50p so the solvability search is exact, and needs every person's combination of prices to
  differ."""

# ruff: noqa: S101
# Asserts restate what the params already checked.

from __future__ import annotations

import itertools
import random
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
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
    "CoinModelGenerator",
    "CoinModelGeneratorParams",
    "CoinModelParams",
    "accepts",
    "check_coin_model",
    "example",
    "feedback",
    "find_subset",
]

Task = Literal["group", "pair", "match", "add", "move", "split", "share", "left"]
Pence = Literal[1, 2, 5, 10, 20, 50, 100, 200]
_DENOMINATIONS = (1, 2, 5, 10, 20, 50, 100, 200)
SHARE_RULES: dict[str, str] = {
    "wrong_total": "Everyone needs things worth the same amount",
    "item_used_twice": "Each thing can only be given once",
    "same_combination": "Give each person different things",
    "not_fewest": "Check who gets the fewest things",
    "not_most": "Check who gets the most things",
}
MAX_SHARE_TARGET = 50
MAX_COMBINATIONS = 2000
_MAX_LIST = 200
_ID = r"^[A-Za-z0-9_-]{1,20}$"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Coin(_Frozen):
    id: str = Field(pattern=_ID)
    p: Pence


class Holder(_Frozen):
    id: str = Field(pattern=_ID)
    coins: tuple[str, ...] = ()
    value: int | None = Field(default=None, ge=0, le=400)
    label: str | None = Field(default=None, max_length=40)


class Row(_Frozen):
    id: str = Field(pattern=_ID)
    coins: tuple[str, ...] = ()
    target: int = Field(ge=0, le=200)


class Item(_Frozen):
    id: str = Field(pattern=_ID)
    p: int = Field(ge=1, le=200)
    unlimited: bool = False


class CoinModelParams(_Frozen):
    task: Task
    coins: tuple[Coin, ...] = Field(default=(), max_length=40)
    target: int | None = Field(default=None, ge=1, le=200)
    min_groups: int = Field(default=3, ge=1, le=20)
    worked: tuple[str, ...] = ()
    holders: tuple[Holder, ...] = Field(default=(), max_length=12)
    rows: tuple[Row, ...] = Field(default=(), max_length=4)
    addable: tuple[Pence, ...] = (1,)
    paid: int | None = Field(default=None, ge=0, le=8000)
    items: tuple[Item, ...] = Field(default=(), max_length=30)
    people: tuple[str, ...] = Field(default=(), max_length=6)
    fewest: str | None = None
    most: str | None = None
    instruction: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def _check(self) -> CoinModelParams:
        coin_ids = [c.id for c in self.coins]
        for ids in (coin_ids, [h.id for h in self.holders], [r.id for r in self.rows], [i.id for i in self.items]):
            if len(set(ids)) != len(ids):
                raise ValueError("ids must be unique")
        named = [i for h in self.holders for i in h.coins] + [i for r in self.rows for i in r.coins]
        if set(named) - set(coin_ids) or set(self.worked) - set(coin_ids) or len(set(named)) != len(named):
            raise ValueError("holders, rows and worked name each coin once, from coins")
        if any(h.coins and h.value is not None and h.value != self.total(h.coins) for h in self.holders):
            raise ValueError("a holder's value must be what its coins are worth")
        self._check_task()
        return self

    def _check_task(self) -> None:
        task = self.task
        if task in ("group", "pair", "share") and self.target is None:
            raise ValueError(f"{task} needs a target")
        if task in ("pair", "match") and len(self.holders) < 2:
            raise ValueError(f"{task} needs at least two holders")
        if task == "match" and any(h.value is None and not h.coins for h in self.holders):
            raise ValueError("a matched holder needs coins or a value")
        if task == "add":
            if not self.rows or not self.addable:
                raise ValueError("add needs rows and addable coins")
            for row in self.rows:
                if find_subset(sorted(self.addable) * 200, row.target - self.total(row.coins)) is None:
                    raise ValueError(f"row {row.id} cannot reach its target")
        if task in ("move", "left"):
            if self.paid is None or self.paid > self.total_all or (task == "move" and self.paid == self.total_all):
                raise ValueError("paid must be less than the total")
            if find_subset([c.p for c in self.coins], self.total_all - self.paid) is None:
                raise ValueError("the change cannot be made from the coins")
        if task == "split" and self.rows:
            if len(self.rows) != 2 or sum(r.target for r in self.rows) != self.total_all:
                raise ValueError("split targets are two piles making the total")
            if find_subset([c.p for c in self.coins], self.rows[0].target) is None:
                raise ValueError("the piles cannot be made from the coins")
        if task == "share":
            self._check_share()

    def _check_share(self) -> None:
        assert self.target is not None
        if self.target > MAX_SHARE_TARGET or not 2 <= len(self.people) <= 6 or not self.items:
            raise ValueError("share needs items, 2 to 6 people and a target of at most 50")
        if len(set(self.people)) != len(self.people) or {self.fewest, self.most} - {None, *self.people}:
            raise ValueError("fewest and most name people")
        if _share_solution(self) is None:
            raise ValueError("no way to share the items")

    @property
    def total_all(self) -> int:
        return sum(c.p for c in self.coins)

    def total(self, ids: Sequence[str]) -> int:
        value = {c.id: c.p for c in self.coins}
        return sum(value[i] for i in ids)

    def holder_value(self, holder: Holder) -> int:
        return holder.value if holder.value is not None else self.total(holder.coins)


def find_subset(values: Sequence[int], amount: int) -> list[int] | None:
    """Indices of `values` that add to `amount`, or None. A table of reachable sums, so it is quick for 40 coins."""
    if amount < 0 or amount > 10_000:
        return None
    reach: dict[int, list[int]] = {0: []}
    for index, value in enumerate(values):
        for total, used in list(reach.items()):
            if total + value <= amount and total + value not in reach:
                reach[total + value] = [*used, index]
        if amount in reach:
            break
    return reach.get(amount)


# ---------------------------------------------------------------- share


def _combinations(p: CoinModelParams) -> Iterator[Counter[str]]:
    """Every bag of item ids worth exactly the target (bags of equal price lists are all listed)."""
    assert p.target is not None
    items = p.items

    # reach[i]: the amounts items[i:] can make. Walking only into those means no branch is a dead end, so taking the
    # first few bags is bounded work even when nothing adds to the target.
    reach: list[set[int]] = [{0}]
    for item in reversed(items):
        made = set(reach[-1])
        for total in sorted(reach[-1]):
            more = total + item.p
            while more <= p.target:
                made.add(more)
                if not item.unlimited:
                    break
                more += item.p
        reach.append(made)
    reach.reverse()

    def walk(start: int, left: int, bag: Counter[str]) -> Iterator[Counter[str]]:
        if left == 0:
            yield Counter(bag)
            return
        for i in range(start, len(items)):
            item = items[i]
            following = i if item.unlimited else i + 1
            if left - item.p in reach[following]:
                bag[item.id] += 1
                yield from walk(following, left - item.p, bag)
                bag[item.id] -= 1
                if not bag[item.id]:
                    del bag[item.id]

    yield from walk(0, p.target, Counter())


def _prices(p: CoinModelParams, bag: Counter[str]) -> tuple[int, ...]:
    price = {i.id: i.p for i in p.items}
    return tuple(sorted(price[i] for i, n in bag.items() for _ in range(n)))


def _share_solution(p: CoinModelParams) -> dict[str, list[str]] | None:
    """One sharing that keeps every rule, found by trying combinations (bounded)."""
    unlimited = {i.id for i in p.items if i.unlimited}
    bags = list(itertools.islice(_combinations(p), MAX_COMBINATIONS))
    steps = 0

    def place(i: int, used: set[str], chosen: list[Counter[str]]) -> list[Counter[str]] | None:
        nonlocal steps
        steps += 1
        if steps > 100_000:
            return None
        if i == len(p.people):
            return chosen if not _share_fault(p, chosen) else None
        for bag in bags:
            if any(item in used for item in bag):
                continue
            if _prices(p, bag) in {_prices(p, other) for other in chosen}:
                continue
            found = place(i + 1, used | (set(bag) - unlimited), [*chosen, bag])
            if found:
                return found
        return None

    result = place(0, set(), [])
    if result is None:
        return None
    return {person: list(bag.elements()) for person, bag in zip(p.people, result, strict=True)}


def _share_fault(p: CoinModelParams, bags: Sequence[Counter[str]]) -> str | None:
    """The first rule a whole sharing breaks, given each person's items in `people` order."""
    price = {i.id: i.p for i in p.items}
    if any(sum(price[i] * n for i, n in bag.items()) != p.target for bag in bags):
        return "wrong_total"
    limited = Counter[str]()
    for bag in bags:
        limited.update({i: n for i, n in bag.items() if not next(x for x in p.items if x.id == i).unlimited})
    if any(n > 1 for n in limited.values()):
        return "item_used_twice"
    if len({_prices(p, bag) for bag in bags}) != len(bags):
        return "same_combination"
    sizes = dict(zip(p.people, (sum(bag.values()) for bag in bags), strict=True))
    for person, best, reason in ((p.fewest, min, "not_fewest"), (p.most, max, "not_most")):
        if person is not None and (
            sizes[person] != best(sizes.values()) or list(sizes.values()).count(sizes[person]) > 1
        ):
            return reason
    return None


# ---------------------------------------------------------------- judging


def _ids(raw: object, known: set[str]) -> list[str] | None:
    """A list of known ids, or None (unknown ids, non-strings, huge lists)."""
    if not isinstance(raw, (list, tuple)):
        return None
    items = cast("Sequence[object]", raw)
    if len(items) > _MAX_LIST:
        return None
    out: list[str] = []
    for item in items:
        if not isinstance(item, str) or item not in known:
            return None
        out.append(item)
    return out


def _lists(raw: object, known: set[str]) -> list[list[str]] | None:
    if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > _MAX_LIST:
        return None
    out: list[list[str]] = []
    for item in cast("Sequence[object]", raw):
        ids = _ids(item, known)
        if ids is None:
            return None
        out.append(ids)
    return out


def _mapping(raw: object) -> Mapping[str, object] | None:
    if not isinstance(raw, Mapping) or len(cast("Mapping[object, object]", raw)) > _MAX_LIST:
        return None
    return cast("Mapping[str, object]", raw)


_INVALID = Verdict(False, 0.0, "invalid_value")


def _group(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    groups = _lists(data.get("groups"), {c.id for c in p.coins})
    if groups is None:
        return _INVALID
    groups = [g for g in groups if g]  # an unused box on the board is not a wrong group
    flat = [i for g in groups for i in g]
    if len(set(flat)) != len(flat):
        return Verdict(False, 0.0, "coin_used_twice")
    if set(flat) & set(p.worked):
        return Verdict(False, 0.0, "used_example_coin")
    good = sum(p.total(g) == p.target for g in groups)
    share = min(good, p.min_groups) / p.min_groups
    if good < len(groups):
        return Verdict(False, share if share < 1 else (p.min_groups - 1) / p.min_groups, "wrong_total")
    if good < p.min_groups:
        return Verdict(False, share, "too_few_groups")
    return Verdict(True, 1.0)


def _max_pairs(values: Sequence[int], target: int) -> int:
    counts = Counter(values)
    pairs = sum(min(counts[v], counts[target - v]) for v in list(counts) if 2 * v < target)
    return pairs + (counts[target // 2] // 2 if target % 2 == 0 else 0)


def _pair(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    ids = {h.id for h in p.holders}
    totals = _mapping(data.get("totals"))
    pairs = _lists(data.get("pairs"), ids)
    if totals is None or pairs is None or set(totals) - ids:
        return _INVALID
    value = {h.id: p.holder_value(h) for h in p.holders}
    right = sum(is_strict_int(totals.get(h)) and totals.get(h) == value[h] for h in value)
    flat = [i for pair in pairs for i in pair]
    best = _max_pairs(list(value.values()), cast("int", p.target))
    score = (right + min(len(pairs), best)) / (len(value) + best) if best else right / len(value)
    if any(len(pair) != 2 for pair in pairs) or len(set(flat)) != len(flat):
        return Verdict(False, min(score, 0.9), "not_disjoint_pairs")
    if any(value[a] + value[b] != p.target for a, b in pairs):
        return Verdict(False, min(score, 0.9), "wrong_pair")
    if right < len(value):
        return Verdict(False, score, "wrong_total")
    if len(pairs) < best:
        return Verdict(False, score, "missed_pair")
    return Verdict(True, 1.0)


def _match(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    groups = _lists(data.get("groups"), {h.id for h in p.holders})
    if groups is None:
        return _INVALID
    flat = [i for g in groups for i in g]
    if len(set(flat)) != len(flat):
        return Verdict(False, 0.0, "used_twice")
    value = {h.id: p.holder_value(h) for h in p.holders}
    wanted = [{h for h in value if value[h] == v} for v in set(value.values())]
    made = [set(g) for g in groups if g]
    good = sum(w in made or (len(w) == 1 and not (w & set(flat))) for w in wanted)
    if any(len({value[i] for i in g}) > 1 for g in made):
        return Verdict(False, min(good / len(wanted), 0.9), "unequal_match")
    if good < len(wanted):
        return Verdict(False, good / len(wanted), "incomplete_match")
    return Verdict(True, 1.0)


def _add(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    added = _mapping(data.get("added"))
    if added is None or set(added) - {r.id for r in p.rows}:
        return _INVALID
    good = 0
    reason: str | None = None
    for row in p.rows:
        raw = added.get(row.id, [])
        if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > _MAX_LIST:
            return _INVALID
        coins = cast("Sequence[object]", raw)
        if any(not is_strict_int(c) or c not in _DENOMINATIONS for c in coins):
            return _INVALID
        total = p.total(row.coins) + sum(cast("Sequence[int]", coins))
        if any(c not in p.addable for c in coins):
            reason = reason or "coin_not_allowed"
        elif total != row.target:
            reason = reason or ("too_much" if total > row.target else "too_little")
        else:
            good += 1
    return Verdict(True, 1.0) if reason is None else Verdict(False, good / len(p.rows), reason)


def _change(p: CoinModelParams, after: object) -> Verdict:
    ids = _ids(after, {c.id for c in p.coins})
    if ids is None or len(set(ids)) != len(ids):
        return _INVALID
    left = p.total_all - cast("int", p.paid)
    got = p.total(ids)
    if got == left:
        return Verdict(True, 1.0)
    return Verdict(False, 0.0, "paid_amount" if got == p.paid else "wrong_total")


def _left(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    if "amount" not in data:
        return _change(p, data.get("after"))
    amount = data.get("amount")
    if not is_strict_int(amount) or not 0 <= amount <= 8000:
        return _INVALID
    if amount == p.total_all - cast("int", p.paid):
        return Verdict(True, 1.0)
    return Verdict(False, 0.0, "paid_amount" if amount == p.paid else "wrong_total")


def _split(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    piles = _lists(data.get("piles"), {c.id for c in p.coins})
    entered = data.get("entered")
    if piles is None or len(piles) != 2 or not isinstance(entered, (list, tuple)):
        return _INVALID
    values = cast("Sequence[object]", entered)
    if len(values) != 2 or not all(is_strict_int(v) for v in values):
        return _INVALID
    flat = [i for pile in piles for i in pile]
    if len(set(flat)) != len(flat):
        return Verdict(False, 0.0, "coin_used_twice")
    if len(flat) != len(p.coins):
        return Verdict(False, 0.0, "coins_left_over")
    totals = [p.total(pile) for pile in piles]
    if p.rows and totals != [r.target for r in p.rows]:
        return Verdict(False, 0.0, "wrong_split")
    good = sum(t == v for t, v in zip(totals, values, strict=True))
    return Verdict(True, 1.0) if good == 2 else Verdict(False, good / 2, "wrong_total")


def _share(p: CoinModelParams, data: Mapping[str, object]) -> Verdict:
    shares = _mapping(data.get("shares"))
    if shares is None or set(shares) - set(p.people):
        return _INVALID
    bags: list[Counter[str]] = []
    for person in p.people:
        ids = _ids(shares.get(person, []), {i.id for i in p.items})
        if ids is None:
            return _INVALID
        bags.append(Counter(ids))
    fault = _share_fault(p, bags)
    if fault is None:
        return Verdict(True, 1.0)
    price = {i.id: i.p for i in p.items}
    good = sum(sum(price[i] * n for i, n in b.items()) == p.target for b in bags)
    return Verdict(False, min(good / len(bags), 0.9), fault)


_CHECKS = {
    "group": _group,
    "pair": _pair,
    "match": _match,
    "add": _add,
    "split": _split,
    "share": _share,
    "left": _left,
}


def check_coin_model(p: CoinModelParams, response: object) -> Verdict:
    if not isinstance(response, Mapping):
        return _INVALID
    data = cast("Mapping[str, object]", response)
    if p.task == "move":
        return _change(p, data.get("after"))
    return _CHECKS[p.task](p, data)


def feedback(p: CoinModelParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    """For `group`, a status per box with the running total of a wrong one; for `share`, the first broken rule."""
    if not isinstance(response, Mapping):
        return []
    data = cast("Mapping[str, object]", response)
    if p.task == "group":
        groups = _lists(data.get("groups"), {c.id for c in p.coins})
        if groups is None:
            return []
        out: list[tuple[Literal["correct", "wrong"] | None, str]] = []
        for group in groups:
            total = p.total(group)
            if not group:
                out.append((None, ""))
            elif total == p.target:
                out.append(("correct", ""))
            else:
                out.append(("wrong", f"This group makes {total}p, we need {p.target}p"))
        return out
    if p.task == "share":
        verdict = check_coin_model(p, cast("object", response))
        return [] if verdict.correct else [("wrong", SHARE_RULES.get(verdict.reason or "", "Look again"))]
    return []


def accepts(p: CoinModelParams, response: object) -> bool:
    return check_coin_model(p, response).correct


def _example_groups(p: CoinModelParams) -> list[list[str]]:
    """Disjoint groups of the target, found by trying each smallest coin first (bounded backtracking)."""
    free = sorted((c for c in p.coins if c.id not in p.worked), key=lambda c: -c.p)
    target = cast("int", p.target)
    groups: list[list[str]] = []
    while len(groups) < p.min_groups:
        found = find_subset([c.p for c in free], target)
        if found is None:
            break
        groups.append([free[i].id for i in found])
        free = [c for i, c in enumerate(free) if i not in found]
    return groups


def example(p: CoinModelParams) -> dict[str, Any]:
    """One response that keeps the rules."""
    if p.task == "group":
        return {"groups": _example_groups(p)}
    if p.task in ("pair", "match"):
        value = {h.id: p.holder_value(h) for h in p.holders}
        if p.task == "match":
            groups = [[h for h in value if value[h] == v] for v in sorted(set(value.values()))]
            return {"groups": [g for g in groups if len(g) > 1]}
        free = list(value)
        pairs: list[list[str]] = []
        for a, b in itertools.combinations(value, 2):
            if a in free and b in free and value[a] + value[b] == p.target:
                pairs.append([a, b])
                free = [f for f in free if f not in (a, b)]
        return {"totals": value, "pairs": pairs}
    if p.task == "add":
        added: dict[str, list[int]] = {}
        for row in p.rows:
            pool = sorted(p.addable, reverse=True) * 200
            found = find_subset(pool, row.target - p.total(row.coins))
            added[row.id] = [pool[i] for i in cast("list[int]", found)]
        return {"added": added}
    if p.task in ("move", "left"):
        amount = p.total_all - cast("int", p.paid)
        found = cast("list[int]", find_subset([c.p for c in p.coins], amount))
        if p.task == "left":
            return {"amount": amount}
        return {"after": [p.coins[i].id for i in found]}
    if p.task == "split":
        target = p.rows[0].target if p.rows else p.total([c.id for c in p.coins[: len(p.coins) // 2]])
        found = cast("list[int]", find_subset([c.p for c in p.coins], target))
        first = [p.coins[i].id for i in found]
        second = [c.id for c in p.coins if c.id not in first]
        return {"piles": [first, second], "entered": [p.total(first), p.total(second)]}
    return {"shares": _share_solution(p)}


def solvable(p: CoinModelParams) -> bool:
    return accepts(p, example(p))


# ---------------------------------------------------------------- generator


_INSTRUCTIONS: dict[str, str] = {
    "group": "Make groups of coins that are worth {target}p each. Some coins may be left over.",
    "pair": "Write each total, then join two that make {target}p.",
    "match": "Join the amounts that are worth the same.",
    "add": "Add coins to make each row up to its amount.",
    "move": "You pay {paid}p. Put the coins that are left in the After box.",
    "split": "Split the coins into two piles and write what each is worth.",
    "share": "Give each person things worth {target}p, all in different ways.",
    "left": "You pay {paid}p. How much is left?",
}


def _instruction(p: CoinModelParams) -> str:
    text = p.instruction or _INSTRUCTIONS[p.task].format(target=p.target, paid=p.paid)
    if not p.instruction and p.task == "share":
        rules = [f" {p.fewest} gets the fewest things." if p.fewest else "",
                 f" {p.most} gets the most things." if p.most else ""]  # fmt: skip
        text += "".join(rules)
    if p.task == "split" and p.rows:
        # Appended to authored words too: the checker holds the piles to these amounts.
        text += f" The first pile must be worth {p.rows[0].target}p and the second {p.rows[1].target}p."
    return text


def build_stimulus(p: CoinModelParams) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": "coin_model", "task": p.task, "instruction": _instruction(p)}
    if p.task in ("group", "move", "left", "split"):
        out["coins"] = [{"id": c.id, "p": c.p} for c in p.coins]
    by_id = {c.id: c.p for c in p.coins}

    def shown(ids: Sequence[str]) -> list[dict[str, Any]]:
        return [{"id": i, "p": by_id[i]} for i in ids]

    if p.task in ("pair", "match"):
        # A drawn sum or bar has no coins, so its value is all there is to draw.
        out["holders"] = [
            {"id": h.id, "label": h.label, "coins": shown(h.coins)} | ({} if h.coins else {"value": h.value})
            for h in p.holders
        ]
    if p.task == "add":
        out["rows"] = [{"id": r.id, "coins": shown(r.coins), "target": r.target} for r in p.rows]
        out["addable"] = sorted(p.addable)
    if p.task == "group":
        out["worked"] = list(p.worked)
        out["min_groups"] = p.min_groups
    if p.task in ("move", "left"):
        out["paid"] = p.paid
    if p.task == "split" and p.rows:
        out["rows"] = [{"id": r.id, "target": r.target} for r in p.rows]
    if p.task == "share":
        out["items"] = [{"id": i.id, "p": i.p, "unlimited": i.unlimited} for i in p.items]
        out["people"] = list(p.people)
    return out


class CoinModelGeneratorParams(PooledParams, _Frozen):
    task: Task | Literal["any"] = "any"
    item: CoinModelParams | None = None


class _Purse:
    """Makes uniquely named coins."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.coins: list[dict[str, Any]] = []

    def add(self, pence: int) -> str:
        coin_id = f"c{len(self.coins) + 1}"
        self.coins.append({"id": coin_id, "p": pence})
        return coin_id

    def make(self, amount: int) -> list[str]:
        """Coins worth `amount`, randomly chosen from 1p, 2p, 5p and 10p."""
        ids: list[str] = []
        while amount:
            pence = self.rng.choice([d for d in (1, 2, 5, 10) if d <= amount])
            ids.append(self.add(pence))
            amount -= pence
        return ids


def _make(task: Task, rng: random.Random) -> CoinModelParams:
    purse = _Purse(rng)
    data: dict[str, Any] = {"task": task}
    if task == "group":
        target = rng.choice((5, 10))
        for _ in range(4):
            purse.make(target)
        for _ in range(rng.randint(0, 3)):
            purse.add(rng.choice((1, 2)))
        data |= {"target": target, "min_groups": 3}
    elif task == "pair":
        target = rng.randint(8, 15)
        values: list[int] = []
        for _ in range(2):
            first = rng.randint(2, target - 2)
            values += [first, target - first]
        rng.shuffle(values)
        data |= {
            "target": target,
            "holders": [{"id": f"h{i + 1}", "coins": purse.make(v)} for i, v in enumerate(values)],
        }
    elif task == "match":
        first, second, third = rng.sample(range(3, 16), 3)
        values = [first, first, second, second, third, third]
        rng.shuffle(values)
        data["holders"] = [{"id": f"h{i + 1}", "coins": purse.make(v)} for i, v in enumerate(values)]
    elif task == "add":
        rows: list[dict[str, Any]] = []
        for i in range(2):
            have = rng.randint(2, 9)
            rows.append({"id": f"r{i + 1}", "coins": purse.make(have), "target": have + rng.randint(1, 6)})
        data |= {"rows": rows, "addable": [1, 2, 5]}
    elif task in ("move", "left"):
        total = rng.randint(8, 20)
        # `move` must leave something to put in After; `left` may spend it all.
        spent = rng.randint(2, total if task == "left" else total - 1)
        left = total - spent
        purse.make(left)
        purse.make(spent)
        data["paid"] = spent
    elif task == "split":
        purse.make(rng.randint(8, 20))
        if len(purse.coins) < 2:
            purse.add(2)
    else:
        target = rng.choice((5, 6, 10))
        data |= {
            "target": target,
            "people": ["person-1", "person-2"],
            "items": [{"id": f"s{n}", "p": n, "unlimited": True} for n in (1, 2, 3, 5)],
            "fewest": "person-1",
        }
    rng.shuffle(purse.coins)
    data["coins"] = purse.coins
    return CoinModelParams.model_validate(data)


def _item(key: Mapping[str, Any]) -> CoinModelParams:
    return CoinModelParams.model_validate(key["item"])


class CoinModelGenerator:
    """Native generator for `strata.maths.coin_model@1`; `params.item` plays an authored question."""

    ref = "strata.maths.coin_model"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return CoinModelGeneratorParams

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
        p = cast("CoinModelGeneratorParams", params)
        item = p.item
        if item is None:
            tasks: tuple[Task, ...] = ("group", "pair", "match", "add", "move", "split", "share", "left")
            item = _make(p.task if p.task != "any" else rng.choice(tasks), rng)
        stimulus = build_stimulus(item)
        prompt = format_text(wording.prompt, literal(stimulus["instruction"]), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=str(example(item)),
            stimulus=stimulus,
            key={"item": item.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_coin_model(_item(key), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        item = _item(key)
        good = example(item)
        empty: dict[str, dict[str, Any]] = {
            "group": {"groups": []},
            "pair": {"totals": {}, "pairs": []},
            "match": {"groups": []},
            "add": {"added": {}},
            "move": {"after": []},
            "split": {"piles": [[], []], "entered": [0, 0]},
            "share": {"shares": {}},
            "left": {"amount": item.total_all + 1},
        }
        # An empty board is right for some authored items (all values differ, rows already full), so ask the checker.
        wrong = check_coin_model(item, empty[item.task])
        traps = (
            () if wrong.correct else (TrapResponse(response=empty[item.task], misconception=cast("str", wrong.reason)),)
        )
        return SampleResponses(valid=(good,), invalid=({}, dict.fromkeys(empty[item.task], "x")), traps=traps)

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        item = _item(key)
        issues: list[str] = []
        if not solvable(item):
            issues.append("The example response is not accepted.")
        if {"totals", "example", "answer"} & set(built.stimulus):
            issues.append("Stimulus must not leak the key.")
        return issues
