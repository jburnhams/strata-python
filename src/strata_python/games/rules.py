"""One class per game: where counters are, which moves a draw allows and what a move does.

Every rule set is pure: positions live in `Table.at`, randomness is the engine's (cards and dice), so a game replays from
its seed. Where the source book's board or rule was unreadable (birds, grid, mice, kittens) the choice made is data on
the class, so it can change without touching the engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

__all__ = ["RULESETS", "Move", "Ruleset", "Space", "Table"]


@dataclass(frozen=True)
class Space:
    """A place on the board. `x`, `y` are 0 to 1 across and down."""

    id: str
    x: float
    y: float
    next: tuple[str, ...] = ()
    kind: str | None = None  # "start", "goal" or "arrow"
    effect: str | None = None  # where an arrow leads
    number: int | None = None  # raspberries in a basket, places in a snail


@dataclass(frozen=True)
class Move:
    piece: str
    source: str
    to: str


@dataclass
class Table:
    """The mutable board state the rules read and change."""

    players: tuple[str, ...]
    spaces: dict[str, Space]
    at: dict[str, str] = field(default_factory=dict[str, str])  # piece id -> space id
    owner: dict[str, str] = field(default_factory=dict[str, str])  # piece id -> player id
    routes: dict[str, tuple[str, ...]] = field(default_factory=dict[str, "tuple[str, ...]"])
    goals: dict[str, str] = field(default_factory=dict[str, str])
    starts: dict[str, str] = field(default_factory=dict[str, str])
    skip: set[str] = field(default_factory=set[str])
    moved_last: dict[str, str] = field(default_factory=dict[str, str])

    def others_at(self, space: str, player: str) -> list[str]:
        return [p for p, s in self.at.items() if s == space and self.owner[p] != player]


Effect = tuple[str, str, str | None, str | None]  # (name, piece, from, to)


class Ruleset:
    """Base class: subclasses say how the board is set up and what each draw allows."""

    name: str = ""
    kind: str = "track"  # how the board is drawn: track, grid, slots, baskets, snails
    cards: ClassVar[dict[int, int] | None] = None  # None: thrown with dice
    dice: int = 0
    variants: tuple[str, ...] = ()
    completion = False  # score_mode default
    custom_board = False
    fences: tuple[tuple[float, float, float, float], ...] = ()

    def __init__(self, variant: str | None = None) -> None:
        self.variant = variant

    def setup(self, players: Sequence[str]) -> Table:
        raise NotImplementedError

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        raise NotImplementedError

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        table.at[move.piece] = move.to
        return []

    def walks(self, table: Table, player: str, drawn: Sequence[int]) -> list[dict[str, Any]]:
        """The spaces each legal move passes over, in order; with no legal move, how far the throw gets (`short`)."""
        moves = self.moves(table, player, drawn)
        if moves:
            return [
                {"piece": m.piece, "from": m.source, "spaces": self.path(table, player, m, drawn), "short": False}
                for m in moves
            ]
        out: list[dict[str, Any]] = []
        for piece, at in table.at.items():
            if table.owner[piece] == player:
                spaces = self.overshoot(table, player, at, drawn)
                if spaces is not None:
                    out.append({"piece": piece, "from": at, "spaces": spaces, "short": True})
        return out

    def path(self, table: Table, player: str, move: Move, drawn: Sequence[int] = ()) -> list[str]:
        route = table.routes.get(player)
        if route and move.source in route and move.to in route:
            return list(route[route.index(move.source) + 1 : route.index(move.to) + 1])
        return [move.to]

    def overshoot(self, table: Table, player: str, at: str, drawn: Sequence[int]) -> list[str] | None:
        """The spaces left when a throw is too big to use (None where there is nothing to count along)."""
        route = table.routes.get(player)
        return list(route[route.index(at) + 1 :]) if route and at in route else None

    def winners(self, table: Table) -> list[str]:
        """Who has won, or an empty list while the game goes on."""
        return [p for p in table.players if self._home(table, p)]

    def _home(self, table: Table, player: str) -> bool:
        mine = [s for piece, s in table.at.items() if table.owner[piece] == player]
        return bool(mine) and all(s == table.goals[player] for s in mine)

    def value(self, table: Table, player: str, move: Move) -> float:
        """How good a move is for the computer opponent; bigger is better."""
        route = table.routes.get(player)
        if route and move.to in route and move.source in route:
            return route.index(move.to) - route.index(move.source) + 0.01 * route.index(move.to)
        return 0.0


# ---------------------------------------------------------------- collecting games


class Baskets(Ruleset):
    name = "baskets"
    kind = "baskets"
    cards: ClassVar = {0: 2, 1: 5, 2: 2, 3: 1}
    target = 5
    counts = (0, 0, 1, 1, 1, 1, 1, 2, 2, 3)

    def setup(self, players: Sequence[str]) -> Table:
        spaces = {
            f"b{i}": Space(f"b{i}", 0.1 + 0.2 * (i % 5), 0.3 + 0.4 * (i // 5), number=n)
            for i, n in enumerate(self.counts)
        }
        return Table(tuple(players), spaces)

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        taken = set(table.at.values())
        piece = f"{player}#{sum(o == player for o in table.owner.values()) + 1}"
        return [
            Move(piece, f"supply:{player}", s.id)
            for s in table.spaces.values()
            if s.number == drawn[0] and s.id not in taken
        ]

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        table.owner[move.piece] = player
        table.at[move.piece] = move.to
        return []

    def total(self, table: Table, player: str) -> int:
        return sum(table.spaces[s].number or 0 for p, s in table.at.items() if table.owner[p] == player)

    def winners(self, table: Table) -> list[str]:
        reached = [p for p in table.players if self.total(table, p) >= self.target]
        if reached:
            return reached
        if len(set(table.at.values())) == len(table.spaces):
            best = max(self.total(table, p) for p in table.players)
            return [p for p in table.players if self.total(table, p) == best]
        return []


class Hedgehog(Ruleset):
    name = "hedgehog"
    kind = "slots"
    cards: ClassVar = {0: 3, 1: 4, 2: 3, 3: 2}
    variants = ("remove",)
    circles = 5

    def setup(self, players: Sequence[str]) -> Table:
        rows = len(players)
        spaces = {
            f"{p}:{i}": Space(f"{p}:{i}", 0.05 + 0.18 * i, (r + 0.5) / rows, number=i)
            for r, p in enumerate(players)
            for i in range(self.circles + 1)
        }
        table = Table(tuple(players), spaces)
        first = self.circles if self.variant == "remove" else 0
        for p in players:
            table.at[p] = f"{p}:{first}"
            table.owner[p] = p
            table.goals[p] = f"{p}:{self.circles - first}"
        return table

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        here = int(table.at[player].rsplit(":", 1)[1])
        step = -drawn[0] if self.variant == "remove" else drawn[0]
        there = here + step
        if step == 0 or not 0 <= there <= self.circles:
            return []
        return [Move(player, table.at[player], f"{player}:{there}")]

    def path(self, table: Table, player: str, move: Move, drawn: Sequence[int] = ()) -> list[str]:
        a, b = (int(x.rsplit(":", 1)[1]) for x in (move.source, move.to))
        way = 1 if b > a else -1
        return [f"{player}:{i}" for i in range(a + way, b + way, way)]

    def overshoot(self, table: Table, player: str, at: str, drawn: Sequence[int]) -> list[str] | None:
        if not drawn[0]:
            return None  # nothing was thrown, so there is nothing to count
        end = 0 if self.variant == "remove" else self.circles
        here = int(at.rsplit(":", 1)[1])
        way = 1 if end >= here else -1
        return [f"{player}:{i}" for i in range(here + way, end + way, way)]


class Snails(Ruleset):
    name = "snails"
    kind = "snails"
    cards: ClassVar = {1: 2, 2: 2, 3: 2, 4: 3, 5: 3}
    sizes = (1, 2, 2, 2, 2, 3, 3, 4, 5)

    def setup(self, players: Sequence[str]) -> Table:
        spaces = {
            f"s{i}": Space(f"s{i}", 0.17 + 0.33 * (i % 3), 0.17 + 0.33 * (i // 3), number=n)
            for i, n in enumerate(self.sizes)
        }
        return Table(tuple(players), spaces)

    def _filled(self, table: Table, space: str) -> int:
        return sum(s == space for s in table.at.values())

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        piece = f"{player}#{sum(o == player for o in table.owner.values()) + 1}"
        return [
            Move(piece, f"supply:{player}", s.id)
            for s in table.spaces.values()
            if s.number == drawn[0] and self._filled(table, s.id) < drawn[0]
        ]

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        table.owner[move.piece] = player
        table.at[move.piece] = move.to
        return []

    def winners(self, table: Table) -> list[str]:
        if len(table.at) < sum(self.sizes):
            return []
        counts = {p: sum(o == p for o in table.owner.values()) for p in table.players}
        return [p for p, n in counts.items() if n == max(counts.values())]


# ---------------------------------------------------------------- track games


def _ring(count: int, players: Sequence[str]) -> Table:
    """A ring of `count` spaces; each player starts at their own point, laps once and steps off home."""
    import math

    def point(i: float, radius: float) -> tuple[float, float]:
        angle = 2 * math.pi * i / count
        return round(0.5 + radius * math.sin(angle), 4), round(0.5 - radius * math.cos(angle), 4)

    spaces = {f"r{i}": Space(f"r{i}", *point(i, 0.42), next=(f"r{(i + 1) % count}",)) for i in range(count)}
    table = Table(tuple(players), spaces)
    for n, p in enumerate(players):
        offset = n * count // len(players)
        home = f"home:{p}"
        spaces[home] = Space(home, *point(offset, 0.18), kind="goal")
        table.routes[p] = (*(f"r{(offset + i) % count}" for i in range(count)), home)
        table.starts[p] = f"r{offset}"
        table.goals[p] = home
    return table


class Turtles(Ruleset):
    name = "turtles"
    cards: ClassVar = {1: 2, 2: 2, 3: 3, 4: 3, 5: 2}
    size = 16

    def setup(self, players: Sequence[str]) -> Table:
        table = _ring(self.size, players)
        for p in players:
            table.at[p] = table.starts[p]
            table.owner[p] = p
        return table

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        route = table.routes[player]
        there = route.index(table.at[player]) + drawn[0] - 1
        if drawn[0] < 2 or there >= len(route):
            return []
        return [Move(player, table.at[player], route[there])]

    def overshoot(self, table: Table, player: str, at: str, drawn: Sequence[int]) -> list[str] | None:
        return None if drawn[0] < 2 else super().overshoot(table, player, at, drawn)  # a 1 is no steps

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        for other in table.others_at(move.to, player):
            back = table.starts[table.owner[other]]
            effects.append(("bump", other, move.to, back))
            table.at[other] = back
        table.at[move.piece] = move.to
        return effects


class Birds(Ruleset):
    """Each player has two feet; the one behind steps (the other one if level), and both must get home exactly."""

    name = "birds"
    dice = 1
    size = 20

    def setup(self, players: Sequence[str]) -> Table:
        table = _ring(self.size, players)
        for p in players:
            for foot in ("L", "R"):
                table.at[f"{p}:{foot}"] = table.starts[p]
                table.owner[f"{p}:{foot}"] = p
        return table

    def _trailing(self, table: Table, player: str) -> str:
        route = table.routes[player]
        left, right = f"{player}:L", f"{player}:R"
        a, b = route.index(table.at[left]), route.index(table.at[right])
        if a == b:
            return right if table.moved_last.get(player) == left else left
        return left if a < b else right

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        route = table.routes[player]
        foot = self._trailing(table, player)
        there = route.index(table.at[foot]) + drawn[0]
        return [Move(foot, table.at[foot], route[there])] if there < len(route) else []

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        for other in table.others_at(move.to, player):
            route = table.routes[table.owner[other]]
            here = route.index(table.at[other])
            if here + 1 < len(route):
                effects.append(("push", other, table.at[other], route[here + 1]))
                table.at[other] = route[here + 1]
        table.at[move.piece] = move.to
        table.moved_last[player] = move.piece
        return effects


class GraphTrack(Ruleset):
    """A track with forks: a move follows `next` exactly n steps, so the goal needs an exact throw."""

    custom_board = True

    def default_board(self) -> tuple[list[Space], str, str]:
        raise NotImplementedError

    def __init__(
        self, variant: str | None = None, board: tuple[list[Space], dict[str, str], str] | None = None
    ) -> None:
        super().__init__(variant)
        self.board = board

    def setup(self, players: Sequence[str]) -> Table:
        if self.board:
            listed, starts, goal = self.board
        else:
            listed, start, goal = self.default_board()
            starts = dict.fromkeys(players, start)
        table = Table(tuple(players), {s.id: s for s in listed})
        for p in players:
            table.at[p] = table.starts[p] = starts[p]
            table.owner[p] = p
            table.goals[p] = goal
        return table

    def reach(self, table: Table, source: str, steps: int) -> list[str]:
        here = {source}
        for _ in range(steps):
            here = {n for s in here for n in table.spaces[s].next}
        return sorted(here)

    def distance(self, table: Table, player: str, space: str) -> int:
        """Fewest steps from `space` to the goal."""
        frontier, steps, seen = {space}, 0, {space}
        while frontier and table.goals[player] not in frontier:
            frontier = {n for s in frontier for n in table.spaces[s].next} - seen
            seen |= frontier
            steps += 1
        return steps

    def value(self, table: Table, player: str, move: Move) -> float:
        return float(self.distance(table, player, move.source) - self.distance(table, player, move.to))

    def throws(self, drawn: Sequence[int]) -> list[int]:
        """The step counts this draw allows."""
        return [drawn[0]]

    def path(self, table: Table, player: str, move: Move, drawn: Sequence[int] = ()) -> list[str]:
        """The way along `next` that takes exactly the steps thrown; the shortest way when no throw is given."""
        for steps in self.throws(drawn) if drawn else ():
            layer: dict[str, list[str]] = {move.source: []}
            for _ in range(steps):
                layer = {n: [*way, n] for s, way in layer.items() for n in table.spaces[s].next}
            if move.to in layer:
                return layer[move.to]
        ways: list[list[str]] = [[move.source]]
        seen = {move.source}
        while ways:
            way = ways.pop(0)
            for n in table.spaces[way[-1]].next:
                if n == move.to:
                    return [*way[1:], n]
                if n not in seen:
                    seen.add(n)
                    ways.append([*way, n])
        return [move.to]

    def overshoot(self, table: Table, player: str, at: str, drawn: Sequence[int]) -> list[str] | None:
        if not any(self.throws(drawn)):
            return None
        out: list[str] = []
        while table.spaces[at].next:
            at = table.spaces[at].next[0]
            out.append(at)
        return out


def _snake(ids: Sequence[str], columns: int) -> list[tuple[float, float]]:
    rows = (len(ids) + columns - 1) // columns
    out: list[tuple[float, float]] = []
    for i in range(len(ids)):
        row, col = divmod(i, columns)
        if row % 2:
            col = columns - 1 - col
        out.append((round((col + 0.5) / columns, 4), round(1 - (row + 0.5) / rows, 4)))
    return out


def _line(ids: Sequence[str], columns: int, arrows: dict[str, str]) -> list[Space]:
    out: list[Space] = []
    for i, (name, (x, y)) in enumerate(zip(ids, _snake(ids, columns), strict=True)):
        following = (ids[i + 1],) if i + 1 < len(ids) else ()
        kind = "start" if i == 0 else "goal" if not following else "arrow" if name in arrows else None
        out.append(Space(name, x, y, following, kind, arrows.get(name)))
    return out


class Dog(GraphTrack):
    name = "dog"
    dice = 1
    variants = ("plus_one",)
    completion = True

    def default_board(self) -> tuple[list[Space], str, str]:
        ids = [f"d{i}" for i in range(20)]
        spaces = {s.id: s for s in _line(ids, 5, {})}
        # The short way round: from d4 by k0 and k1 to d10.
        spaces["d4"] = Space("d4", spaces["d4"].x, spaces["d4"].y, ("d5", "k0"))
        spaces["k0"] = Space("k0", 0.82, 0.62, ("k1",))
        spaces["k1"] = Space("k1", 0.66, 0.5, ("d10",))
        return list(spaces.values()), "d0", "d19"

    def throws(self, drawn: Sequence[int]) -> list[int]:
        return [drawn[0] + (1 if self.variant == "plus_one" else 0)]

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        steps = self.throws(drawn)[0]
        return [Move(player, table.at[player], to) for to in self.reach(table, table.at[player], steps)]

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        others = [o for o in table.others_at(move.to, player) if move.to != table.starts[table.owner[o]]]
        table.at[move.piece] = move.to
        if not others:
            return effects
        if self.variant != "plus_one":
            table.skip.add(player)
            return [("miss", move.piece, move.to, move.to)]
        for other in others:
            back = self._back(table, table.owner[other], move.to, 3)
            effects.append(("bump", other, move.to, back))
            table.at[other] = back
        return effects

    def _back(self, table: Table, player: str, space: str, steps: int) -> str:
        for _ in range(steps):
            before = sorted(s.id for s in table.spaces.values() if space in s.next)
            if not before or space == table.starts[player]:
                break
            space = before[0]
        return space


class Difference(GraphTrack):
    name = "difference"
    dice = 2
    completion = True

    def default_board(self) -> tuple[list[Space], str, str]:
        return _line([f"t{i}" for i in range(20)], 5, {}), "t0", "t19"

    def throws(self, drawn: Sequence[int]) -> list[int]:
        return [abs(drawn[0] - drawn[1])]

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        steps = self.throws(drawn)[0]
        if not steps:
            return []
        return [Move(player, table.at[player], to) for to in self.reach(table, table.at[player], steps)]

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        for other in table.others_at(move.to, player):
            back = table.starts[table.owner[other]]
            if move.to != back:
                effects.append(("bump", other, move.to, back))
                table.at[other] = back
        table.at[move.piece] = move.to
        return effects


class Mice(GraphTrack):
    name = "mice"
    dice = 2
    arrows: ClassVar = {"m4": "m9", "m12": "m7", "m18": "m23", "m26": "m22"}

    def default_board(self) -> tuple[list[Space], str, str]:
        return _line([f"m{i}" for i in range(31)], 6, self.arrows), "m0", "m30"

    def throws(self, drawn: Sequence[int]) -> list[int]:
        return sorted(set(drawn))

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        found: list[Move] = []
        for value in self.throws(drawn):
            found += [Move(player, table.at[player], to) for to in self.reach(table, table.at[player], value)]
        return list(dict.fromkeys(found))

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        here = move.to
        table.at[move.piece] = here
        arrow = table.spaces[here].effect
        if arrow:
            effects.append(("arrow", move.piece, here, arrow))
            here = arrow
        # An occupied space sends the mouse one further, never past the hole.
        while here != table.goals[player] and here != table.starts[player] and table.others_at(here, player):
            step = table.spaces[here].next[0]
            effects.append(("further", move.piece, here, step))
            here = step
        table.at[move.piece] = here
        return effects


# ---------------------------------------------------------------- grid games


class Squares(Ruleset):
    """A 7 by 7 board; cells `c{x}_{y}`, y growing downwards."""

    kind = "grid"
    dice = 1
    side = 7
    corners: tuple[tuple[int, int], ...] = ()

    def cell(self, x: int, y: int) -> str:
        return f"c{x}_{y}"

    def position(self, space: str) -> tuple[int, int]:
        x, y = space[1:].split("_")
        return int(x), int(y)

    def path(self, table: Table, player: str, move: Move, drawn: Sequence[int] = ()) -> list[str]:
        (x, y), (a, b) = self.position(move.source), self.position(move.to)
        steps = max(abs(a - x), abs(b - y))
        return [self.cell(x + (a - x) * i // steps, y + (b - y) * i // steps) for i in range(1, steps + 1)]

    def setup(self, players: Sequence[str]) -> Table:
        n = self.side
        spaces = {
            self.cell(x, y): Space(self.cell(x, y), (x + 0.5) / n, (y + 0.5) / n) for y in range(n) for x in range(n)
        }
        table = Table(tuple(players), spaces)
        for i, p in enumerate(players):
            start = self.cell(*self.corners[i])
            table.at[p] = table.starts[p] = start
            table.owner[p] = p
            table.goals[p] = self.cell(*self.goal_of(i))
        return table

    def goal_of(self, index: int) -> tuple[int, int]:
        raise NotImplementedError

    def value(self, table: Table, player: str, move: Move) -> float:
        gx, gy = self.position(table.goals[player])

        def away(space: str) -> int:
            x, y = self.position(space)
            return abs(x - gx) + abs(y - gy)

        return 100.0 if move.to == table.goals[player] else float(away(move.source) - away(move.to))


class GridGame(Squares):
    """Odd: left or right. Even: up or down. Exactly that many; never onto another counter."""

    name = "grid"
    corners = ((3, 6), (3, 0), (0, 3), (6, 3))

    def goal_of(self, index: int) -> tuple[int, int]:
        x, y = self.corners[index]
        return 6 - x, 6 - y

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        n = drawn[0]
        x, y = self.position(table.at[player])
        ends = [(x - n, y), (x + n, y)] if n % 2 else [(x, y - n), (x, y + n)]
        return [
            Move(player, table.at[player], self.cell(a, b))
            for a, b in ends
            if 0 <= a < self.side and 0 <= b < self.side and not table.others_at(self.cell(a, b), player)
        ]


class Kittens(Squares):
    """Move the throw or six minus it, in a straight line that does not cross the fence, to finish on the milk."""

    name = "kittens"
    corners = ((0, 6), (6, 0), (6, 6), (0, 0))
    milk = (3, 3)
    # The fence stands between columns 2 and 3 for rows 2 to 4.
    blocked_rows = (2, 3, 4)
    fences = ((3 / 7, 2 / 7, 3 / 7, 5 / 7),)

    def goal_of(self, index: int) -> tuple[int, int]:
        return self.milk

    def _crosses(self, x: int, y: int, a: int, b: int) -> bool:
        return y == b and y in self.blocked_rows and min(x, a) <= 2 < max(x, a)

    def moves(self, table: Table, player: str, drawn: Sequence[int]) -> list[Move]:
        x, y = self.position(table.at[player])
        out: list[Move] = []
        for n in sorted({drawn[0], 6 - drawn[0]} - {0}):
            for a, b in ((x - n, y), (x + n, y), (x, y - n), (x, y + n)):
                if 0 <= a < self.side and 0 <= b < self.side and not self._crosses(x, y, a, b):
                    out.append(Move(player, table.at[player], self.cell(a, b)))
        return out

    def apply(self, table: Table, player: str, move: Move, drawn: Sequence[int]) -> list[Effect]:
        effects: list[Effect] = []
        if move.to != table.goals[player]:
            for other in table.others_at(move.to, player):
                table.skip.add(table.owner[other])
                effects.append(("miss", other, move.to, move.to))
        table.at[move.piece] = move.to
        return effects


RULESETS: dict[str, type[Ruleset]] = {
    cls.name: cls for cls in (Baskets, Hedgehog, Snails, Turtles, Dog, Birds, GridGame, Difference, Mice, Kittens)
}


def describe_space(space: Space) -> dict[str, Any]:
    """A space as the board draws it."""
    out: dict[str, Any] = {"id": space.id, "x": space.x, "y": space.y}
    if space.next:
        out["next"] = list(space.next)
    if space.kind:
        out["kind"] = space.kind
    if space.effect:
        out["effect"] = space.effect
    if space.number is not None:
        out["number"] = space.number
    return out
