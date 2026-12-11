"""Answer checks for the exercise components in strata-react, so the server judges and the browser only draws.

Every Strata app keeps its answer keys on the server (a round's key never reaches the browser), and the new components
(`Hotspots`, `CycleWheel`, `ChartBuilder`, `GridWorld` and `ProgramTray`, `StepSequencer` and `BeatTap`, `StampGrid`,
`Experiment`) each report an answer in the same plain shapes. This module judges them. Standard library only, pure
functions, no clock and no random numbers, so a check repeats exactly and a decision log can replay it.

    check_hotspot((0.31, 0.62), {"wales": Rect(0.2, 0.5, 0.4, 0.8), "england": Rect(0.4, 0.3, 0.7, 0.9)}, "wales")
    check_cycle(["spring", "summer", "autumn", "winter"], ["summer", "autumn", "winter", "spring"])  # right, rotated
    run(World(width=4, height=1, start=(0, 0), heading="east", goal=(3, 0)), ["forward", ("repeat", 3, ["forward"])])

Every check returns a `Verdict`: `correct`, a `score` from 0 to 1 (a share of what was right, for partial credit and for
the learner model's evidence) and `reason`, the name of a near miss when the answer is wrong in a known way
(`"reversed"`, `"off_by_one"`, `"late"`, `"mirrored"`), else `None`. Reasons are fixed words, never sentences, so an app
can count them as misconceptions the way Flashtap reads its distractors.

Why it is shaped this way:

- **One verdict type.** Flashtap stores an attempt with a right or wrong and a named trap; every checker fills those two
  and the share, so a new component needs no new storage.
- **The program is data, run by the server.** GridWorld rounds come in three kinds (predict where it ends, fix the bug,
  build the program); all three are judged by running the program here, so there is no answer key to get out of step
  with the rules.
- **Scene rules are pure functions** (`floats`, `shadow`, `attracted`, `plant_outcome`): the Experiment frame draws what
  they say, and the check against the learner's prediction uses the same function, so the picture cannot disagree with
  the mark.
- **Beats are judged against the learner's own start.** A learner tapping along to a pulse starts after a count-in of
  their own, so the first tap fixes the grid unless the caller gives `start`; what is judged is steadiness and the
  tempo, not a reaction time.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

__all__ = [
    "Circle",
    "Heading",
    "Polygon",
    "Program",
    "Rect",
    "Region",
    "Run",
    "Verdict",
    "World",
    "attracted",
    "check_beat",
    "check_copy",
    "check_counts",
    "check_cycle",
    "check_extreme",
    "check_hotspot",
    "check_labels",
    "check_order",
    "check_pairs",
    "check_polygon",
    "check_prediction",
    "check_route",
    "check_run",
    "check_scene",
    "check_symmetry",
    "floats",
    "in_region",
    "mirror",
    "plant_outcome",
    "run",
    "shadow",
]


@dataclass(frozen=True)
class Verdict:
    """The result of one check: right or wrong, how much was right, and the named near miss if there is one."""

    correct: bool
    score: float
    reason: str | None = None


_RIGHT = Verdict(True, 1.0)


def _share(right: int, total: int) -> float:
    return right / total if total else 1.0


# ---------------------------------------------------------------- Hotspots


@dataclass(frozen=True)
class Rect:
    """A box in the picture's own units (0 to 1 across and down, or any units the points use)."""

    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class Circle:
    """A disc: a centre and a radius."""

    x: float
    y: float
    r: float


@dataclass(frozen=True)
class Polygon:
    """A closed outline, vertices in order (a country on a map)."""

    points: tuple[tuple[float, float], ...]


Region = Rect | Circle | Polygon


def in_region(point: tuple[float, float], region: Region) -> bool:
    """Whether `point` is in `region`; the edge counts as inside, so a tap on a border is not a miss."""
    x, y = point
    if isinstance(region, Rect):
        return min(region.x0, region.x1) <= x <= max(region.x0, region.x1) and min(region.y0, region.y1) <= y <= max(
            region.y0, region.y1
        )
    if isinstance(region, Circle):
        return math.hypot(x - region.x, y - region.y) <= region.r
    pts = region.points
    if len(pts) < 3:
        raise ValueError("a polygon needs at least three points")
    inside = False
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1], strict=True):
        if _on_segment(point, (ax, ay), (bx, by)):
            return True
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _on_segment(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    if abs(cross) > 1e-9:
        return False
    return (
        min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
    )


def check_hotspot(point: tuple[float, float], regions: Mapping[str, Region], named: str) -> Verdict:
    """A tap on the picture, asked to find `named`. Wrong reasons: `other:<id>` (another region) or `outside`."""
    if named not in regions:
        raise ValueError(f"no region named {named!r}")
    if in_region(point, regions[named]):
        return _RIGHT
    for key, region in regions.items():
        if key != named and in_region(point, region):
            return Verdict(False, 0.0, f"other:{key}")
    return Verdict(False, 0.0, "outside")


def check_labels(placed: Mapping[str, str], key: Mapping[str, str]) -> Verdict:
    """Labels dropped on regions (`placed` and `key` map label to region id). The share is labels in the right region.

    Reasons: `missing` (a label not placed), `swapped` (every label is on some region of the key but two or more are on
    each other's).
    """
    right = sum(1 for label, region in key.items() if placed.get(label) == region)
    if right == len(key) and set(placed) <= set(key):
        return _RIGHT
    if any(label not in placed for label in key):
        return Verdict(False, _share(right, len(key)), "missing")
    if sorted(placed.values()) == sorted(key.values()):
        return Verdict(False, _share(right, len(key)), "swapped")
    return Verdict(False, _share(right, len(key)))


# ---------------------------------------------------------------- story rounds: scene, route, pairs


def check_scene(moves: Sequence[tuple[str, str]], key: Mapping[str, str]) -> Verdict:
    """A scene built by dragging objects onto targets. `moves` is every placement as (object, target) in the order they
    were made; only an object's last placement counts (it may be moved), so the check reads the final pairs and judges
    them as `check_labels` does. Extra reason `unplaced` for an object never dropped anywhere, which `check_labels` calls
    `missing`; an object not in the key is `extra`."""
    final: dict[str, str] = {}
    for obj, target in moves:
        final[obj] = target
    v = check_labels(final, key)
    if v.correct:
        return v
    if any(o not in key for o in final):
        return Verdict(False, v.score, "extra")
    return Verdict(False, v.score, "unplaced" if v.reason == "missing" else v.reason)


def check_route(visited: Sequence[str], route: Sequence[str]) -> Verdict:
    """A route drawn through places, as the ordered list of places the learner went through. Tapping the same place
    twice in a row is one visit. Judged as `check_order` does (slot by slot) with `wrong_start` for a route that begins
    elsewhere, the usual slip when the direction of travel is misread."""
    trimmed = [p for i, p in enumerate(visited) if i == 0 or p != visited[i - 1]]
    v = check_order(trimmed, route)
    if not v.correct and trimmed and route and trimmed[0] != route[0] and v.reason is None:
        return Verdict(False, v.score, "wrong_start")
    return v


def check_pairs(chosen: Collection[tuple[str, str]], key: Collection[tuple[str, str]]) -> Verdict:
    """Matching pairs (cause with effect, a thing with its word): `chosen` and `key` are (left, right) pairs, in any
    order. The share is the key's pairs that were made. Reasons: `missing` (fewer pairs made than the key has),
    `extra` (a pair the key does not have, with nothing missing), `crossed` (every left has a partner but two lefts
    have each other's)."""
    made, want = set(chosen), set(key)
    right = len(made & want)
    if made == want:
        return _RIGHT
    share = _share(right, len(want))
    lefts = {a for a, _ in want}
    if (
        {a for a, _ in made} == lefts
        and len(made) == len(want)
        and sorted(b for _, b in made) == sorted(b for _, b in want)
    ):
        return Verdict(False, share, "crossed")
    if len(made) < len(want):
        return Verdict(False, share, "missing")
    return Verdict(False, share, "extra")


# ---------------------------------------------------------------- CycleWheel and ordering


def check_order(placed: Sequence[Hashable], key: Sequence[Hashable]) -> Verdict:
    """A straight order (slot by slot). Reasons: `reversed`, `adjacent_swap` (one neighbouring pair the wrong way round)."""
    if len(placed) != len(key):
        return Verdict(False, 0.0, "missing" if len(placed) < len(key) else "extra")
    right = sum(1 for a, b in zip(placed, key, strict=True) if a == b)
    if right == len(key):
        return _RIGHT
    if list(placed) == list(reversed(key)):
        return Verdict(False, _share(right, len(key)), "reversed")
    wrong = [i for i, (a, b) in enumerate(zip(placed, key, strict=True)) if a != b]
    if (
        len(wrong) == 2
        and wrong[1] == wrong[0] + 1
        and placed[wrong[0]] == key[wrong[1]]
        and placed[wrong[1]] == key[wrong[0]]
    ):
        return Verdict(False, _share(right, len(key)), "adjacent_swap")
    return Verdict(False, _share(right, len(key)))


def check_cycle(placed: Sequence[Hashable], key: Sequence[Hashable], anchor: bool = False) -> Verdict:
    """A circular order: the same ring in the same direction, whichever card is at the top.

    With `anchor=True` the first place is fixed (the wheel starts at winter), so the ring must start where the key does.
    Reasons: `reversed` (the right ring the wrong way round), `missing`, `extra`.
    """
    n = len(key)
    if len(placed) != n:
        return Verdict(False, 0.0, "missing" if len(placed) < n else "extra")
    if len(set(key)) != n:
        raise ValueError("a cycle's items must be different from each other")
    if set(placed) != set(key):
        return Verdict(False, 0.0)
    shifts = [0] if anchor else range(n)
    for s in shifts:
        if all(placed[(i + s) % n] == key[i] for i in range(n)):
            return _RIGHT
    best = max((sum(1 for i in range(n) if placed[(i + s) % n] == key[i]) for s in range(n)), default=0)
    rev = [key[0], *reversed(key[1:])] if anchor else list(reversed(key))
    if any(all(placed[(i + s) % n] == rev[i] for i in range(n)) for s in shifts):
        return Verdict(False, _share(best, n), "reversed")
    return Verdict(False, _share(best, n))


# ---------------------------------------------------------------- ChartBuilder


def check_counts(made: Mapping[str, int], key: Mapping[str, int]) -> Verdict:
    """A chart's counts per category against the key. Share = categories exactly right.

    Reasons: `off_by_one` (one category one out: the usual tally slip), `swapped` (the right counts under the wrong
    categories), `missing_category`, `extra_category`.
    """
    right = sum(1 for k, v in key.items() if made.get(k, 0) == v)
    if right == len(key) and all(v == 0 for k, v in made.items() if k not in key):
        return _RIGHT
    score = _share(right, len(key))
    if any(k not in made for k in key):
        return Verdict(False, score, "missing_category")
    if any(k not in key for k in made):
        return Verdict(False, score, "extra_category")
    if len(key) - right == 1 and sum(abs(made[k] - v) for k, v in key.items()) == 1:
        return Verdict(False, score, "off_by_one")
    if Counter(made.values()) == Counter(key.values()):
        return Verdict(False, score, "swapped")
    return Verdict(False, score)


# ---------------------------------------------------------------- GridWorld and ProgramTray

Heading = Literal["north", "east", "south", "west"]
_HEADINGS: tuple[Heading, ...] = ("north", "east", "south", "west")
_STEP = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}  # y grows downwards, as on screen

# A program step is a name ("forward", "left", "right"), ("repeat", n, [steps]) or ("if", "blocked"|"on_goal", [then],
# [else]); a program is a list of steps.
Program = Sequence[object]


@dataclass(frozen=True)
class World:
    """A grid with a character on it. Cells are (x, y) from the top left; `walls` and `hazards` are cell sets."""

    width: int
    height: int
    start: tuple[int, int]
    heading: Heading
    goal: tuple[int, int]
    walls: frozenset[tuple[int, int]] = frozenset()
    hazards: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("a world needs at least one cell")
        if self.heading not in _HEADINGS:
            raise ValueError(f"heading must be one of {', '.join(_HEADINGS)}")
        for cell in (self.start, self.goal, *self.walls, *self.hazards):
            if not self.contains(cell):
                raise ValueError(f"cell {cell} is outside the grid")

    def contains(self, cell: tuple[int, int]) -> bool:
        """Whether `cell` is on the grid."""
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height


@dataclass(frozen=True)
class Run:
    """What a program did: every cell visited in order, where it ended, and how it stopped.

    `outcome` is `finished` (all steps ran), `bumped` (a move into a wall or off the grid: the character stays put and
    the run goes on, as a toy does, and `bumps` counts them), `fell` (onto a hazard: the run stops) or `too_long`.
    """

    path: tuple[tuple[int, int], ...]
    end: tuple[int, int]
    heading: Heading
    outcome: Literal["finished", "fell", "too_long"]
    bumps: int
    steps: int
    reached_goal: bool


def run(world: World, program: Program, max_steps: int = 1000) -> Run:
    """Run `program` on `world` and return what happened; deterministic, and refuses a malformed step."""
    state = _State(world)
    _go(state, program, max_steps)
    return Run(
        tuple(state.path), state.pos, state.heading, state.outcome, state.bumps, state.steps, state.pos == world.goal
    )


class _State:
    """The character mid-run; kept apart from `Run` so the result is immutable."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.pos = world.start
        self.heading: Heading = world.heading
        self.path = [world.start]
        self.bumps = 0
        self.steps = 0
        self.outcome: Literal["finished", "fell", "too_long"] = "finished"

    def blocked(self) -> bool:
        dx, dy = _STEP[self.heading]
        nxt = (self.pos[0] + dx, self.pos[1] + dy)
        return not self.world.contains(nxt) or nxt in self.world.walls


def _as_tuple(step: object) -> Sequence[object]:
    return cast("tuple[object, ...]", step) if isinstance(step, tuple) else ()


def _steps_of(step: object, value: object) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"bad step {step!r}")
    return cast("Sequence[object]", value)


def _go(st: _State, steps: Sequence[object], max_steps: int) -> bool:
    """Run `steps`; False once the run has stopped (fell, or too long)."""
    for step in steps:
        st.steps += 1
        if st.steps > max_steps:
            st.outcome = "too_long"
            return False
        tup = _as_tuple(step)
        if step == "forward":
            if st.blocked():
                st.bumps += 1
                continue
            dx, dy = _STEP[st.heading]
            st.pos = (st.pos[0] + dx, st.pos[1] + dy)
            st.path.append(st.pos)
            if st.pos in st.world.hazards:
                st.outcome = "fell"
                return False
        elif step in ("left", "right"):
            st.heading = _HEADINGS[(_HEADINGS.index(st.heading) + (1 if step == "right" else -1)) % 4]
        elif (
            isinstance(step, tuple)
            and len(cast("tuple[object, ...]", step)) == 3
            and cast("tuple[object, ...]", step)[0] == "repeat"
        ):
            n, body = tup[1], tup[2]
            if type(n) is not int or n < 0:
                raise ValueError(f"bad repeat {step!r}")
            inner = _steps_of(tup, body)
            if not inner:
                continue  # nothing to run, so a huge count must not spin
            for _ in range(n):
                if not _go(st, inner, max_steps):
                    return False
        elif (
            isinstance(step, tuple)
            and len(cast("tuple[object, ...]", step)) == 4
            and cast("tuple[object, ...]", step)[0] == "if"
        ):
            cond, then, other = tup[1], tup[2], tup[3]
            if cond not in ("blocked", "on_goal"):
                raise ValueError(f"bad if {step!r}")
            then_steps, other_steps = _steps_of(tup, then), _steps_of(tup, other)
            truth = st.blocked() if cond == "blocked" else st.pos == st.world.goal
            if not _go(st, then_steps if truth else other_steps, max_steps):
                return False
        else:
            raise ValueError(f"unknown step {step!r}")
    return True


def check_run(world: World, program: Program) -> Verdict:
    """A built program: right when it ends on the goal. Reasons: `fell`, `too_long`, `short` (stopped on the path,
    nearer the goal than it began), `overshot` (passed over the goal and went on), `wrong_way` (turned the wrong way)."""
    r = run(world, program)
    if r.outcome == "fell":
        return Verdict(False, 0.0, "fell")
    if r.outcome == "too_long":
        return Verdict(False, 0.0, "too_long")
    if r.reached_goal:
        return _RIGHT
    before = _distance(world.start, world.goal)
    after = _distance(r.end, world.goal)
    score = max(0.0, 1 - after / before) if before else 0.0
    if world.goal in r.path:
        return Verdict(False, score, "overshot")
    return Verdict(False, score, "short" if after < before else "wrong_way")


def check_prediction(world: World, program: Program, predicted: tuple[int, int]) -> Verdict:
    """A predicted end cell against where the program really ends (the predict round). Reasons: `one_step_out`
    (a cell beside the real one), `stopped_early` (a cell the path went through)."""
    r = run(world, program)
    if predicted == r.end:
        return _RIGHT
    if _distance(predicted, r.end) == 1:
        return Verdict(False, 0.0, "one_step_out")
    if predicted in r.path:
        return Verdict(False, 0.0, "stopped_early")
    return Verdict(False, 0.0)


def _distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---------------------------------------------------------------- StepSequencer and BeatTap


def check_beat(
    onsets_ms: Sequence[float], bpm: float, beats: int, tolerance_ms: float, start_ms: float | None = None
) -> Verdict:
    """Taps along to a steady pulse of `bpm`, `beats` taps wanted; each is right within `tolerance_ms` of its beat.

    The grid starts at `start_ms` (a count-in the app played) else at the first tap, so the tempo and steadiness are
    judged, not the first reaction. The share is the beats tapped in time. Reasons: `too_few`, `too_many`, `rushing`
    (the taps drift earlier and earlier), `dragging` (later and later), `early` or `late` (a steady offset).
    """
    if bpm <= 0 or beats < 1 or tolerance_ms <= 0:
        raise ValueError("bpm and tolerance must be positive and beats at least 1")
    if not onsets_ms:
        return Verdict(False, 0.0, "too_few")
    period = 60000.0 / bpm
    ordered = sorted(onsets_ms)
    origin = ordered[0] if start_ms is None else start_ms
    taps = ordered[:beats]
    errors = [t - (origin + i * period) for i, t in enumerate(taps)]
    good = sum(1 for e in errors if abs(e) <= tolerance_ms)
    score = _share(good, beats)
    if len(onsets_ms) > beats:
        return Verdict(False, score, "too_many")
    if len(taps) < beats:
        return Verdict(False, score, "too_few")
    if good == beats:
        return _RIGHT
    drift = errors[-1] - errors[0]
    if drift < -tolerance_ms:
        return Verdict(False, score, "rushing")
    if drift > tolerance_ms:
        return Verdict(False, score, "dragging")
    mean = sum(errors) / len(errors)
    return Verdict(False, score, "early" if mean < 0 else "late")


# ---------------------------------------------------------------- StampGrid

Grid = Sequence[Sequence[Hashable]]


def mirror(grid: Grid, axis: Literal["vertical", "horizontal"]) -> list[list[Hashable]]:
    """The grid reflected: `vertical` axis swaps left and right, `horizontal` swaps top and bottom."""
    rows = [list(r) for r in grid]
    return [r[::-1] for r in rows] if axis == "vertical" else rows[::-1]


def check_symmetry(grid: Grid, axis: Literal["vertical", "horizontal"]) -> Verdict:
    """Whether the grid is its own mirror image about `axis`; the share is cells that match their reflection."""
    reflected = mirror(grid, axis)
    cells = sum(len(r) for r in grid)
    same = sum(1 for a, b in zip(grid, reflected, strict=True) for x, y in zip(a, b, strict=True) if x == y)
    return _RIGHT if same == cells else Verdict(False, _share(same, cells), "not_symmetric")


def check_copy(made: Grid, target: Grid) -> Verdict:
    """A copied pattern against the target. Reasons: `mirrored`, `rotated` (the right picture turned a quarter or half
    turn), `wrong_size`."""
    m = [list(r) for r in made]
    t = [list(r) for r in target]
    if m == t:
        return _RIGHT
    same_size = len(m) == len(t) and all(len(a) == len(b) for a, b in zip(m, t, strict=True))
    cells = sum(len(r) for r in t)
    score = (
        _share(sum(1 for a, b in zip(m, t, strict=True) for x, y in zip(a, b, strict=True) if x == y), cells)
        if same_size
        else 0.0
    )
    if m in (mirror(t, "vertical"), mirror(t, "horizontal")):
        return Verdict(False, score, "mirrored")
    clockwise = [list(r) for r in zip(*t[::-1], strict=True)] if t and len({len(r) for r in t}) == 1 else []
    half = [r[::-1] for r in t[::-1]]
    counter = [list(r) for r in zip(*t, strict=True)][::-1] if clockwise else []
    if m in (clockwise, counter, half):
        return Verdict(False, score, "rotated")
    return Verdict(False, score, None if same_size else "wrong_size")


# ---------------------------------------------------------------- PitchLadder


def check_extreme(chosen: int, values: Sequence[float], want: Literal["highest", "lowest"]) -> Verdict:
    """Which of several sounds is highest (frequency) or lowest, or loudest or quietest (level): `chosen` is an index."""
    if not 0 <= chosen < len(values):
        raise ValueError(f"chosen {chosen} is not one of the {len(values)} values")
    best = max(values) if want == "highest" else min(values)
    return (
        _RIGHT
        if values[chosen] == best
        else Verdict(
            False, 0.0, "opposite" if values[chosen] == (min(values) if want == "highest" else max(values)) else None
        )
    )


# ---------------------------------------------------------------- Experiment scenes


Point = tuple[int, int]


def _cycle_key(points: Sequence[Point]) -> tuple[Point, ...]:
    """A polygon's corners in a form that is the same for any start corner (rotate to the smallest first)."""
    pts = list(points)
    i = pts.index(min(pts))
    return tuple(pts[i:] + pts[:i])


def _moved(points: Sequence[Point]) -> tuple[Point, ...]:
    """The corners moved so the lowest, leftmost one is at the origin, to compare a shape wherever it was drawn."""
    ox, oy = min(points)
    return tuple((x - ox, y - oy) for x, y in points)


def check_polygon(made: Sequence[Point], target: Sequence[Point], *, anywhere: bool = False) -> Verdict:
    """A shape copied by its corners on a dot grid (strata-react `DotGrid`) against the target's corners. It is right
    whichever corner it starts at and whichever way round it goes; with `anywhere` it may also be drawn in another place
    on the grid, else the same shape in another place is `shifted`. Reasons: `too_few` (under three corners or a corner
    used twice), `wrong_count`, `shifted`; the score is the share of the target's corners that were made."""
    if len(made) < 3 or len(set(made)) != len(made):
        return Verdict(False, 0.0, "too_few")
    want = set(target)
    score = _share(len(want & set(made)), len(want))

    def same(a: Sequence[Point], b: Sequence[Point]) -> bool:
        return len(a) == len(b) and (_cycle_key(a) == _cycle_key(b) or _cycle_key(a[::-1]) == _cycle_key(b))

    if same(made, target):
        return _RIGHT
    if len(made) != len(target):
        return Verdict(False, score, "wrong_count")
    if same(_moved(made), _moved(target)):
        return Verdict(True, 1.0) if anywhere else Verdict(False, score, "shifted")
    return Verdict(False, score)


def floats(density: float, fluid: float = 1.0) -> bool:
    """Whether an object of this density floats in a fluid of `fluid` density (water is 1.0); equal density hovers, so
    it counts as sinking. Size is not an input on purpose: a big object floating or a small one sinking is the surprise."""
    return density < fluid


def attracted(material: str) -> bool:
    """Whether a magnet pulls this material. Only iron, steel, nickel and cobalt (not all metals, the usual mistake)."""
    return material.strip().lower() in {"iron", "steel", "nickel", "cobalt"}


def shadow(
    elevation_deg: float, height: float, sun_side: Literal["left", "right"]
) -> tuple[float, Literal["left", "right"]]:
    """The shadow of a post of `height` with the sun `elevation_deg` above the horizon (1 to 90) on `sun_side`: its length
    and the side it falls on, always the side away from the sun. Low sun, long shadow."""
    if not 0 < elevation_deg <= 90:
        raise ValueError("the sun must be above the horizon, 0 to 90 degrees")
    return height / math.tan(math.radians(elevation_deg)), "right" if sun_side == "left" else "left"


def plant_outcome(water: int, light: int) -> Literal["thrives", "weak", "dies"]:
    """A seedling's week with `water` and `light` each 0 (none), 1 (a little) or 2 (plenty): it dies with neither, thrives
    when both are given and at least one is plenty, and is weak otherwise (one missing, or both only a little)."""
    if water not in (0, 1, 2) or light not in (0, 1, 2):
        raise ValueError("water and light are 0, 1 or 2")
    if water == 0 and light == 0:
        return "dies"
    if water >= 1 and light >= 1 and (water == 2 or light == 2):
        return "thrives"
    return "weak"
