"""groups: count and sum what a set of rows holds, grouped by one or more keys, so every app's breakdown table (spend by app, by model,
by request size, by day) groups the same way.

    bands = Bands([1_000, 10_000, 100_000])       # request size in tokens: under 1 000, 1 000 to 9 999, ... 100 000 and over
    bands.of(4_200)                                # "1 000 to 9 999"
    bands.labels                                   # the labels in order, so a table can sort its groups by size
    groups = aggregate(
        rows,
        by={"app": lambda r: r["app"], "size": lambda r: bands.of(r["tokens"])},
        measures={"calls": lambda r: 1, "cost_usd": lambda r: r["cost_usd"]},
    )
    # [{"app": "scan", "size": "1 000 to 9 999", "count": 12, "calls": 12.0, "cost_usd": 0.31}, ...]

Groups come out in the order their first row appears, so sort the rows (or the result) when the order matters. `count` is always there
(the rows in the group); each measure is summed. Pure Python, no numpy, so it runs in any app."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

Row = Mapping[str, Any]


class Bands:
    """Names a number by the band it falls in. `edges` are the ascending lower bounds of every band after the first: with edges [a, b] the
    bands are below a, a up to b, and b and over. `labels` override the default names (one more than `edges`)."""

    def __init__(self, edges: Sequence[float], labels: Sequence[str] | None = None) -> None:
        if list(edges) != sorted(set(edges)):
            raise ValueError("band edges must be ascending and distinct")
        self.edges = list(edges)
        if labels is None:
            labels = [f"under {_num(self.edges[0])}"] if self.edges else ["all"]
            labels += [_span(a, b) for a, b in zip(self.edges, self.edges[1:], strict=False)]
            if self.edges:
                labels.append(f"{_num(self.edges[-1])} and over")
        if len(labels) != len(self.edges) + 1:
            raise ValueError("need one label per band")
        self.labels = list(labels)

    def of(self, value: float) -> str:
        """The label of the band `value` falls in."""
        return self.labels[bisect.bisect_right(self.edges, value)]


def _num(n: float) -> str:
    """1000 -> "1 000": a space for the thousands, so the label reads the same in every app."""
    return f"{int(n):,}".replace(",", " ") if float(n).is_integer() else str(n)


def _span(a: float, b: float) -> str:
    """The label of the band from a up to b (b excluded). Whole-number edges name the last whole number in it ("1 000 to 9 999");
    fractional edges cannot, so they say "under" the upper edge ("1.5 to under 2.5")."""
    if float(a).is_integer() and float(b).is_integer():
        return f"{_num(a)} to {_num(b - 1)}"
    return f"{_num(a)} to under {_num(b)}"


def aggregate(
    rows: Iterable[Row],
    by: Mapping[str, Callable[[Row], Hashable]],
    measures: Mapping[str, Callable[[Row], float]] | None = None,
) -> list[dict[str, Any]]:
    """Group `rows` by the values of `by` (each key's function gives the group's value for a row) and sum each of `measures` per group.
    Each result holds the key values, `count` (rows) and every measure as a float. With no `by` there is one group of all the rows."""
    measures = measures or {}
    # `count` is the result's own column, and a name in both mappings would be one column holding two things: refuse both before reading rows
    if "count" in by or "count" in measures:
        raise ValueError("'count' is the rows of each group: it cannot be a grouping key or a measure")
    shared = sorted(set(by) & set(measures))
    if shared:
        raise ValueError(f"a name cannot be both a grouping key and a measure: {', '.join(shared)}")
    groups: dict[tuple[Hashable, ...], dict[str, Any]] = {}  # group key -> its result dict
    for row in rows:
        key = tuple(f(row) for f in by.values())
        g: dict[str, Any] | None = groups.get(key)
        if g is None:
            g = groups[key] = {**dict(zip(by, key, strict=True)), "count": 0, **dict.fromkeys(measures, 0.0)}
        g["count"] += 1
        for name, f in measures.items():
            g[name] += float(f(row))
    if not groups and not by:
        return [{"count": 0, **dict.fromkeys(measures, 0.0)}]
    return list(groups.values())
