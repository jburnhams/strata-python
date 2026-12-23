"""Picture scenes: a typed list of drawn things with stable ids, which strata-react's `PictureScene` draws.

A scene scores nothing. It is the model behind the pictures a question relies on (counted objects, coins, clocks,
balances, rulers, diagrams): the server lays it out from a family's contents (`build`), checks the picture cannot give
the answer away (`check_alt`) or be uncountable (`layout_problems`), finds what a point touches (`hit`) and replays a
learner's drag events to the positions they left (`replay`).

    spec = {"layout": "scatter", "nodes": [{"id": "a1", "type": "object", "props": {"kind": "apple"}}]}
    scene = build(spec, seed=7)
    stimulus = scene_stimulus(scene, "Count the apples.", "Apples on a table", answers=[1])

Why it is shaped this way:

- **Coordinates are viewBox units**, not pixels, so one scene draws the same at every width. A "cm" is `unit_cm` units,
  tied to the on-screen ruler, never physical size.
- **`at` is the centre and `size` the longer side** of a node's box, so a layout needs no per-type knowledge. A ruler is
  the one exception: its width is `length_cm * unit_cm`, or it would not read true.
- **Hit areas may exceed the art** (44 CSS px on a 768 px screen), decided by depth (a thing in a box over the box),
  then the art itself, then the nearest centre.
- **Layout is deterministic** under `random.Random(seed)`: the same spec and seed give byte-identical nodes. Only kind,
  arrangement and colour marked `"any"` are varied, never what a family scores.
- The geometry here has a twin in strata-react's `lib/scene.ts`; change both together.

Standard library and pydantic only; no clock.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "COLOURS",
    "KINDS",
    "MAX_NODES",
    "Node",
    "Scene",
    "answer_leaks",
    "balance_pans",
    "bbox",
    "build",
    "check_alt",
    "from_groups",
    "hit",
    "hit_size",
    "layout_problems",
    "overlap_fraction",
    "replay",
    "scene_stimulus",
]

Point = tuple[float, float]
Box = tuple[float, float, float, float]

NodeType = Literal[
    "object",
    "shape",
    "coin",
    "die",
    "domino",
    "container",
    "label",
    "line",
    "point",
    "grid",
    "strip",
    "ruler",
    "bottle",
    "balance",
    "clock",
    "numberline",
    "calendar",
    "cubes",
]
Interaction = Literal["none", "tap", "drag", "drop"]
Layout = Literal["free", "row", "grid", "scatter"]
Colour = Literal["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "grey", "black", "white"]
State = Literal["whole", "broken", "lit", "burnt", "fallen", "upright"]

COLOURS: tuple[str, ...] = get_args(Colour)
# The object kinds strata-react draws; any other kind is drawn as a named token.
KINDS: tuple[str, ...] = (
    "apple",
    "ball",
    "balloon",
    "block",
    "boat",
    "book",
    "box",
    "bucket",
    "candle",
    "car",
    "castle",
    "chair",
    "cup",
    "duck",
    "egg",
    "fish",
    "flower",
    "house",
    "ladybird",
    "leaf",
    "pencil",
    "person",
    "star",
    "sweet",
    "toadstool",
    "tree",
)
_VARIED_COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "pink")

MAX_NODES = 200
MAX_EVENTS = 10_000
_MAX_UNITS = 10_000.0
_ID = r"^[a-z0-9-]+$"
# Types a learner counts: they must not hide each other.
_COUNTED = frozenset({"object", "coin", "die", "domino", "shape", "cubes"})


# ---------------------------------------------------------------- props


class _Props(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _ObjectProps(_Props):
    kind: str = Field(min_length=1, max_length=40)
    state: State | None = None
    colour: Colour | None = None
    art: str | None = Field(default=None, min_length=1, max_length=64)  # an Etch picture the app draws instead
    doing: str | None = Field(default=None, min_length=1, max_length=20)  # what a person is seen doing


class _ShapeProps(_Props):
    form: Literal["circle", "ellipse", "semicircle", "polygon"]
    points: list[list[int | float]] | None = Field(default=None, min_length=3, max_length=20)
    colour: Colour | None = None
    fill: bool | None = None


class _CoinProps(_Props):
    pence: Literal[1, 2, 5, 10, 20, 50, 100, 200]


class _DieProps(_Props):
    value: int = Field(ge=1, le=6)


class _DominoProps(_Props):
    left: int = Field(ge=0, le=6)
    right: int = Field(ge=0, le=6)


class _ContainerProps(_Props):
    shape: Literal["oval", "box", "plate", "pot", "purse", "tray", "shelf", "jar"]
    label: str | None = Field(default=None, max_length=40)
    layout: Layout | None = None


class _LabelProps(_Props):
    text: str = Field(min_length=1, max_length=40)


class _LineProps(_Props):
    from_: str | list[int | float] = Field(alias="from")
    to: str | list[int | float]
    dashed: bool | None = None
    arrow: bool | None = None


class _PointProps(_Props):
    pass


class _GridProps(_Props):
    cols: int = Field(ge=1, le=20)
    rows: int = Field(ge=1, le=20)
    # One row of texts per grid row: null is empty, "#" a filled cell, else up to 3 characters.
    cells: list[list[str | None]] | None = None


class _StripProps(_Props):
    cells: int = Field(ge=1, le=30)
    fills: list[Colour | None] | None = None


class _RulerProps(_Props):
    length_cm: int = Field(ge=1, le=30)


class _BottleProps(_Props):
    divisions: int = Field(ge=2, le=40)
    level: int = Field(ge=0, le=40)


class _BalanceProps(_Props):
    tilt: Literal["left", "level", "right"]


class _ClockProps(_Props):
    hour: int = Field(ge=1, le=12)
    minute: Literal[0, 15, 30, 45]


class _NumberLineProps(_Props):
    min: int = Field(ge=-1000, le=1000)
    max: int = Field(ge=-1000, le=1000)
    step: int = Field(ge=1, le=1000)
    labelled: list[int] = Field(max_length=101)


class _CalendarProps(_Props):
    year: int = Field(ge=1900, le=2200)


class _CubesProps(_Props):
    heights: list[list[int]] = Field(min_length=1, max_length=8)


_PROPS: dict[str, type[_Props]] = {
    "object": _ObjectProps,
    "shape": _ShapeProps,
    "coin": _CoinProps,
    "die": _DieProps,
    "domino": _DominoProps,
    "container": _ContainerProps,
    "label": _LabelProps,
    "line": _LineProps,
    "point": _PointProps,
    "grid": _GridProps,
    "strip": _StripProps,
    "ruler": _RulerProps,
    "bottle": _BottleProps,
    "balance": _BalanceProps,
    "clock": _ClockProps,
    "numberline": _NumberLineProps,
    "calendar": _CalendarProps,
    "cubes": _CubesProps,
}


def _finite(value: object) -> bool:
    """A real, bounded number (not a bool)."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and -_MAX_UNITS <= value <= _MAX_UNITS
    )  # NaN fails both comparisons


def _point(value: object) -> Point | None:
    if not isinstance(value, (list, tuple)):
        return None
    items = cast("Sequence[object]", value)
    if len(items) != 2 or not all(_finite(v) for v in items):
        return None
    return float(cast("float", items[0])), float(cast("float", items[1]))


def _check_props(node_type: str, props: dict[str, Any]) -> None:
    model = _PROPS[node_type].model_validate(props)
    if isinstance(model, _ShapeProps):
        if (model.form == "polygon") != (model.points is not None):
            raise ValueError("a polygon needs points, and only a polygon takes them")
        if model.points is not None:
            pts = [_point(p) for p in model.points]
            if any(p is None for p in pts):
                raise ValueError("polygon points must be [x, y] pairs of finite numbers")
            good = cast("list[Point]", pts)
            if max(p[0] for p in good) == min(p[0] for p in good) or max(p[1] for p in good) == min(p[1] for p in good):
                raise ValueError("a polygon needs some width and height")
    elif isinstance(model, _LineProps):
        for end in (model.from_, model.to):
            if not isinstance(end, str) and _point(end) is None:
                raise ValueError("a line end is a node id or an [x, y] pair")
    elif isinstance(model, _GridProps) and model.cells is not None:
        if len(model.cells) != model.rows or any(len(row) != model.cols for row in model.cells):
            raise ValueError("grid cells must be rows x cols")
        if any(cell is not None and len(cell) > 3 for row in model.cells for cell in row):
            raise ValueError("a grid cell holds at most 3 characters")
    elif isinstance(model, _StripProps) and model.fills is not None and len(model.fills) > model.cells:
        raise ValueError("more fills than cells")
    elif isinstance(model, _BottleProps) and model.level > model.divisions:
        raise ValueError("level must be at most divisions")
    elif isinstance(model, _NumberLineProps):
        if model.max <= model.min or (model.max - model.min) % model.step or (model.max - model.min) / model.step > 100:
            raise ValueError("a number line needs max above min, a whole number of steps, at most 100")
        if any(not model.min <= v <= model.max for v in model.labelled):
            raise ValueError("labelled numbers must be on the line")
    elif isinstance(model, _CubesProps):
        width = len(model.heights[0])
        if not 1 <= width <= 8 or any(len(row) != width for row in model.heights):
            raise ValueError("cube heights must be a rectangle of at most 8 x 8")
        if any(not 0 <= h <= 6 for row in model.heights for h in row) or not any(h for r in model.heights for h in r):
            raise ValueError("cube heights are 0 to 6, with at least one cube")


# ---------------------------------------------------------------- model


class Node(BaseModel):
    """One drawn thing: `at` is its centre, `size` its longer side, `in_` (JSON `in`) the node that holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    id: str = Field(pattern=_ID, max_length=40)
    type: NodeType
    at: tuple[float, float]
    size: float = Field(default=80, gt=0, le=_MAX_UNITS, allow_inf_nan=False)
    rotate: int = Field(default=0, ge=0, le=359)
    flip: bool = False
    props: dict[str, Any] = Field(default_factory=dict)
    in_: str | None = Field(default=None, alias="in")
    interactive: Interaction = "none"

    @model_validator(mode="after")
    def _check(self) -> Node:
        if _point(self.at) is None:
            raise ValueError("at must be two finite numbers")
        _check_props(self.type, self.props)
        return self


class Scene(BaseModel):
    """A laid-out scene, as sent in a stimulus. Node order is drawing order, after containers come their contents."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    viewBox: tuple[int, int] = (1000, 700)
    unit_cm: float | None = Field(default=None, gt=0, le=1000, allow_inf_nan=False)
    nodes: tuple[Node, ...] = Field(max_length=MAX_NODES)

    @model_validator(mode="after")
    def _check(self) -> Scene:
        if not all(1 <= v <= _MAX_UNITS for v in self.viewBox):
            raise ValueError("viewBox must be positive")
        by_id = {n.id: n for n in self.nodes}
        if len(by_id) != len(self.nodes):
            raise ValueError("node ids must be unique")
        for node in self.nodes:
            seen = {node.id}
            parent = node.in_
            while parent is not None:
                if parent not in by_id:
                    raise ValueError(f"{node.id} is in an unknown node {parent}")
                if parent in seen:
                    raise ValueError(f"{node.id} is inside itself")
                if by_id[parent].type not in ("container", "balance"):
                    raise ValueError(f"{node.id} can only be in a container or a balance, not {parent}")
                seen.add(parent)
                parent = by_id[parent].in_
            if node.type == "ruler" and self.unit_cm is None:
                raise ValueError("a ruler needs unit_cm")
            if node.type == "line":
                for key in ("from", "to"):
                    end = node.props[key]
                    if isinstance(end, str) and (end not in by_id or by_id[end].type == "line"):
                        raise ValueError(f"line {node.id} ends at an unknown or line node {end}")
        return self

    def to_dict(self) -> dict[str, Any]:
        """The JSON shape the browser draws (`in`, not `in_`)."""
        data = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        if self.unit_cm is None:
            data.pop("unit_cm", None)
        return data

    def node(self, node_id: str) -> Node:
        """The node with this id; `KeyError` if there is none."""
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)


# ---------------------------------------------------------------- geometry


def _cube_extent(heights: Sequence[Sequence[int]]) -> tuple[float, float, float, float]:
    """The isometric drawing's bounds in cube-edge units: (min x, min y, max x, max y)."""
    c = math.sqrt(3) / 2
    xs: list[float] = []
    ys: list[float] = []
    for row, line in enumerate(heights):
        for col, h in enumerate(line):
            if not h:
                continue
            x = (col - row) * c
            base = (col + row) * 0.5
            xs += [x - c, x + c]
            ys += [base - h, base + 1.0]
    return min(xs), min(ys), max(xs), max(ys)


def _dims(node: Node, unit_cm: float | None) -> tuple[float, float]:
    """Width and height before rotation."""
    s = node.size
    p = node.props
    t = node.type
    if t == "shape":
        form = p["form"]
        if form == "ellipse":
            return s, s * 0.6
        if form == "semicircle":
            return s, s * 0.5
        if form == "polygon":
            pts = p["points"]
            w = max(q[0] for q in pts) - min(q[0] for q in pts)
            h = max(q[1] for q in pts) - min(q[1] for q in pts)
            k = s / max(w, h)
            return w * k, h * k
        return s, s
    if t == "domino":
        return s, s * 0.5
    if t == "container":
        fx, fy = {
            "oval": (1.0, 0.6),
            "box": (1.0, 0.7),
            "plate": (1.0, 0.6),
            "pot": (0.8, 1.0),
            "purse": (1.0, 0.8),
            "tray": (1.0, 0.5),
            "shelf": (1.0, 0.15),
            "jar": (0.7, 1.0),
        }[p["shape"]]
        return s * fx, s * fy
    if t == "label":
        return s, s * 0.3
    if t == "grid":
        cols, rows = p["cols"], p["rows"]
        k = s / max(cols, rows)
        return cols * k, rows * k
    if t == "strip":
        return s, s / p["cells"]
    if t == "ruler":
        unit = unit_cm or 1.0
        return p["length_cm"] * unit, min(90.0, max(44.0, unit * 1.2))
    if t == "bottle":
        return s * 0.45, s
    if t == "balance":
        return s, s * 0.7
    if t == "numberline":
        return s, s * 0.15
    if t == "calendar":
        return s, s * 0.8
    if t == "cubes":
        x0, y0, x1, y1 = _cube_extent(p["heights"])
        k = s / max(x1 - x0, y1 - y0)
        return (x1 - x0) * k, (y1 - y0) * k
    return s, s


def _ends(scene: Scene, node: Node) -> tuple[Point, Point]:
    def end(value: Any) -> Point:
        if isinstance(value, str):
            return scene.node(value).at
        return float(value[0]), float(value[1])

    return end(node.props["from"]), end(node.props["to"])


def _rotated_box(at: Point, w: float, h: float, rotate: int) -> Box:
    a = math.radians(rotate)
    cos, sin = abs(math.cos(a)), abs(math.sin(a))
    hw, hh = (w * cos + h * sin) / 2, (w * sin + h * cos) / 2
    return at[0] - hw, at[1] - hh, at[0] + hw, at[1] + hh


def _box(scene: Scene, node: Node) -> Box:
    if node.type == "line":
        (x0, y0), (x1, y1) = _ends(scene, node)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
    w, h = _dims(node, scene.unit_cm)
    return _rotated_box(node.at, w, h, node.rotate)


def bbox(scene: Scene, node_id: str) -> Box:
    """The node's axis-aligned box (x0, y0, x1, y1) in viewBox units, rotation included."""
    return _box(scene, scene.node(node_id))


def hit_size(view_width: float, css_width: float = 768, px: float = 44) -> float:
    """The smallest hit area, in viewBox units, that is `px` CSS pixels when the view is `css_width` wide."""
    return px * view_width / css_width


def _in_polygon(point: Point, pts: Sequence[Point]) -> bool:
    x, y = point
    inside = False
    for i, (x0, y0) in enumerate(pts):
        x1, y1 = pts[i - 1]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if not length else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _art_contains(scene: Scene, node: Node, point: Point) -> bool:
    if node.type == "line":
        a, b = _ends(scene, node)
        return _segment_distance(point, a, b) <= 4
    a = math.radians(-node.rotate)
    dx, dy = point[0] - node.at[0], point[1] - node.at[1]
    x, y = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
    if node.flip:
        x = -x
    w, h = _dims(node, scene.unit_cm)
    hw, hh = w / 2, h / 2
    eps = 1e-9
    if abs(x) > hw + eps or abs(y) > hh + eps:
        return False
    form = node.props.get("form") if node.type == "shape" else None
    if node.type in ("coin", "point", "clock") or form in ("circle", "ellipse"):
        return (x / hw) ** 2 + (y / hh) ** 2 <= 1 + eps
    if form == "semicircle":  # a dome: flat side down, so the circle's centre is at the box's bottom
        return (x / hw) ** 2 + ((y - hh) / h) ** 2 <= 1 + eps
    if form == "polygon":
        raw = node.props["points"]
        x0, y0 = min(q[0] for q in raw), min(q[1] for q in raw)
        k = node.size / max(max(q[0] for q in raw) - x0, max(q[1] for q in raw) - y0)
        return _in_polygon((x, y), [((q[0] - x0) * k - hw, (q[1] - y0) * k - hh) for q in raw])
    return True


def _holders(by_id: Mapping[str, Node], node: Node) -> list[str]:
    """The ids of what holds this node, innermost first."""
    found: list[str] = []
    parent = node.in_
    while parent is not None:
        found.append(parent)
        parent = by_id[parent].in_
    return found


def _depth(by_id: Mapping[str, Node], node: Node) -> int:
    return len(_holders(by_id, node))


def hit(
    scene: Scene,
    point: Sequence[float],
    min_size: float | None = None,
    *,
    only: Callable[[Node], bool] | None = None,
) -> str | None:
    """The id of the node at `point`, or None. Each node's hit area is at least `min_size` square (default: 44 CSS px at
    768 wide). The deepest node wins (a thing in a box over the box), then one whose art holds the point (the one drawn
    last), then the nearest centre."""
    target = _point(point)
    if target is None:
        return None
    least = hit_size(scene.viewBox[0]) if min_size is None else min_size
    by_id = {n.id: n for n in scene.nodes}
    best: tuple[tuple[int, int, int, float, int], str] | None = None
    for order, node in enumerate(scene.nodes):
        if only is not None and not only(node):
            continue
        x0, y0, x1, y1 = _box(scene, node)
        art = _art_contains(scene, node, target)
        if not art:
            gx, gy = max(0.0, (least - (x1 - x0)) / 2), max(0.0, (least - (y1 - y0)) / 2)
            if node.type == "line":
                a, b = _ends(scene, node)
                if _segment_distance(target, a, b) > least / 2:
                    continue
            elif not (x0 - gx <= target[0] <= x1 + gx and y0 - gy <= target[1] <= y1 + gy):
                continue
        distance = math.hypot(target[0] - (x0 + x1) / 2, target[1] - (y0 + y1) / 2)
        key = (_depth(by_id, node), int(art), order if art else 0, -distance, order)
        if best is None or key > best[0]:
            best = (key, node.id)
    return None if best is None else best[1]


def overlap_fraction(a: Box, b: Box) -> float:
    """The shared area as a share of the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smallest = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return 0.0 if smallest <= 0 else w * h / smallest


def balance_pans(node: Node) -> tuple[Point, Point]:
    """Where the two pans of a balance sit (left, right): the lower one is the heavier."""
    if node.type != "balance":
        raise ValueError("only a balance has pans")
    drop = {"left": 1, "level": 0, "right": -1}[node.props["tilt"]] * node.size * 0.1
    x, y = node.at
    reach = node.size * 0.32
    return (x - reach, y + node.size * 0.05 + drop), (x + reach, y + node.size * 0.05 - drop)


def layout_problems(scene: Scene) -> list[str]:
    """What is wrong with the drawing: nodes outside the view, or counted things hiding each other by more than 10%."""
    issues: list[str] = []
    boxes = {n.id: _box(scene, n) for n in scene.nodes}
    width, height = scene.viewBox
    for node in scene.nodes:
        x0, y0, x1, y1 = boxes[node.id]
        if x0 < -0.5 or y0 < -0.5 or x1 > width + 0.5 or y1 > height + 0.5:
            issues.append(f"{node.id} leaves the viewBox")
    by_id = {n.id: n for n in scene.nodes}
    counted = [n for n in scene.nodes if n.type in _COUNTED]
    for i, a in enumerate(counted):
        for b in counted[i + 1 :]:
            # Being in different holders does not stop two things hiding each other; holding one another does.
            if (
                a.id not in _holders(by_id, b)
                and b.id not in _holders(by_id, a)
                and overlap_fraction(boxes[a.id], boxes[b.id]) > 0.1
            ):
                issues.append(f"{a.id} and {b.id} overlap more than 10%")
    return issues


# ---------------------------------------------------------------- replay


def _clamp(value: float, low: float, high: float) -> float:
    return (low + high) / 2 if low > high else max(low, min(high, value))


def _clamp_at(scene: Scene, node: Node, at: Point) -> Point:
    x0, y0, x1, y1 = _box(scene, node.model_copy(update={"at": at}))
    hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
    return _clamp(at[0], hw, scene.viewBox[0] - hw), _clamp(at[1], hh, scene.viewBox[1] - hh)


def _number(value: float) -> int | float:
    return int(value) if value == int(value) else round(value, 3)


def replay(scene: Scene, events: object) -> dict[str, dict[str, Any]]:
    """Where a list of events leaves each moved node: `{id: {"at": [x, y], "in": id | None, "rotate"?: deg}}`.

    Untrusted input: anything malformed is skipped. A `drag` moves a `drag` node (clamped to the view) into the `drop`
    node holding its new centre, worked out here rather than believed from the event; `rotate` turns a ruler. Only the
    first `MAX_EVENTS` are read."""
    state: dict[str, dict[str, Any]] = {}
    if not isinstance(events, (list, tuple)):
        return state
    now = scene
    for raw in cast("Sequence[object]", events)[:MAX_EVENTS]:
        if not isinstance(raw, Mapping):
            continue
        event = cast("Mapping[str, object]", raw)
        kind, node_id = event.get("type"), event.get("node")
        if kind not in ("drag", "rotate") or not isinstance(node_id, str):
            continue
        node = next((n for n in now.nodes if n.id == node_id), None)
        if node is None or node.interactive != "drag":
            continue
        changes: dict[str, Any] = {}
        rotate = event.get("rotate")
        if node.type == "ruler" and isinstance(rotate, int) and not isinstance(rotate, bool):
            changes["rotate"] = rotate % 360
        if kind == "drag":
            to = _point(event.get("to"))
            if to is None:
                continue
            at = _clamp_at(now, node.model_copy(update=changes), to)
            by_id = {n.id: n for n in now.nodes}
            # Never into itself or anything it holds: that would loop the containment.
            drop = hit(
                now,
                at,
                0,
                only=lambda n, me=node.id, held=by_id: (
                    n.interactive == "drop" and n.id != me and me not in _holders(held, n)
                ),
            )
            changes |= {"at": at, "in_": drop}
        if not changes:
            continue
        moved = node.model_copy(update=changes)
        now = now.model_copy(update={"nodes": tuple(moved if n.id == node_id else n for n in now.nodes)})
        entry: dict[str, Any] = {"at": [_number(moved.at[0]), _number(moved.at[1])], "in": moved.in_}
        if moved.rotate != scene.node(node_id).rotate:
            entry["rotate"] = moved.rotate
        state[node_id] = entry
    return state


# ---------------------------------------------------------------- build


_DEFAULT_SIZE = {
    "container": 300.0,
    "balance": 500.0,
    "calendar": 900.0,
    "numberline": 800.0,
    "strip": 600.0,
    "grid": 400.0,
    "clock": 200.0,
    "bottle": 250.0,
}


def _region(node: Node, unit_cm: float | None) -> Box:
    """Where a container's contents go."""
    w, h = _dims(node, unit_cm)
    x, y = node.at
    shape = node.props.get("shape")
    if shape == "shelf":  # things stand on the shelf, above it
        return x - w / 2, y - h / 2 - node.size * 0.25, x + w / 2, y - h / 2
    k = 0.7 if shape in ("oval", "pot", "jar", "plate") else 0.86
    return x - w * k / 2, y - h * k / 2, x + w * k / 2, y + h * k / 2


class _Draft:
    """A node being placed."""

    def __init__(self, data: dict[str, Any], unit_cm: float | None) -> None:
        self.data = data
        at = data.get("at")
        data["at"] = at if at is not None else (0, 0)
        self.placed = at is not None
        self.node = Node.model_validate(data)
        self.unit_cm = unit_cm

    def put(self, at: Point, size: float | None = None) -> None:
        update: dict[str, Any] = {"at": (round(at[0], 1), round(at[1], 1))}
        if size is not None:
            update["size"] = round(size, 1)
        self.node = self.node.model_copy(update=update)
        self.placed = True

    def box(self, inflate: float = 0) -> Box:
        w, h = _dims(self.node, self.unit_cm)
        x0, y0, x1, y1 = _rotated_box(self.node.at, w, h, self.node.rotate)
        return x0 - inflate, y0 - inflate, x1 + inflate, y1 + inflate


def _extent(draft: _Draft) -> tuple[float, float]:
    x0, y0, x1, y1 = draft.box()
    return x1 - x0, y1 - y0


def _grid(todo: list[_Draft], fixed: list[_Draft], region: Box, one_row: bool) -> None:
    x0, y0, x1, y1 = region
    width, height = x1 - x0, y1 - y0
    n = len(todo)
    cols = n if one_row else max(1, min(n, math.ceil(math.sqrt(n * width / height))))
    rows = 1 if one_row else math.ceil(n / cols)
    sizes = [d.node.size for d in todo]
    for _ in range(MAX_NODES):
        cw, ch = width / cols, height / rows
        for draft, size in zip(todo, sizes, strict=True):
            draft.node = draft.node.model_copy(update={"size": size})
            w, h = _extent(draft)
            k = min(1.0, cw * 0.85 / w, ch * 0.85 / h)
            if draft.node.type != "ruler":
                draft.node = draft.node.model_copy(update={"size": round(size * k, 1)})
        free: list[Point] = []
        for i in range(cols * rows):
            row, col = divmod(i, cols)
            cell = (x0 + col * cw, y0 + row * ch, x0 + (col + 1) * cw, y0 + (row + 1) * ch)
            if not any(overlap_fraction(cell, f.box()) > 0.1 for f in fixed):
                free.append(((cell[0] + cell[2]) / 2, (cell[1] + cell[3]) / 2))
        if len(free) >= n:
            for draft, at in zip(todo, free, strict=False):
                draft.put(at)
            return
        if one_row:
            cols += 1
        else:
            rows += 1
    raise ValueError("no room to lay the nodes out")


def _scatter(todo: list[_Draft], fixed: list[_Draft], region: Box, rng: random.Random) -> None:
    x0, y0, x1, y1 = region
    done = list(fixed)
    for draft in todo:
        w, h = _extent(draft)
        gap = 0.15 * draft.node.size
        for _ in range(200):
            if w > x1 - x0 or h > y1 - y0:
                break
            at = (rng.uniform(x0 + w / 2, x1 - w / 2), rng.uniform(y0 + h / 2, y1 - h / 2))
            draft.put(at)
            if not any(overlap_fraction(draft.box(gap), other.box()) > 0 for other in done):
                done.append(draft)
                break
        else:
            _grid(todo, fixed, region, one_row=False)
            return
        if not done or done[-1] is not draft:
            _grid(todo, fixed, region, one_row=False)
            return


def build(spec: Mapping[str, Any], seed: int) -> Scene:
    """Lay a scene out from a family's contents. The spec is a scene whose nodes may leave out `at` and `size`, with a
    `layout` (`row`, `grid` (default), `scatter` or `free`) on the scene and on any container. An object `kind`, or a
    `colour`, of `"any"` is chosen by the seed, one choice for all of them. Raises `ValueError` on a bad spec."""
    rng = random.Random(seed)  # noqa: S311 (layout, repeatable on purpose)
    extra = set(spec) - {"viewBox", "unit_cm", "layout", "nodes"}
    if extra:
        raise ValueError(f"unknown scene fields: {', '.join(sorted(extra))}")
    layout = spec.get("layout", "grid")
    if layout not in get_args(Layout):
        raise ValueError(f"unknown layout {layout!r}")
    view = tuple(cast("Sequence[int]", spec.get("viewBox", (1000, 700))))
    unit_cm = cast("float | None", spec.get("unit_cm"))
    raw = spec.get("nodes")
    if not isinstance(raw, (list, tuple)) or not 1 <= len(cast("Sequence[object]", raw)) <= MAX_NODES:
        raise ValueError(f"nodes must be a list of 1 to {MAX_NODES}")
    any_kind = rng.choice(KINDS)
    any_colour = rng.choice(_VARIED_COLOURS)
    drafts: list[_Draft] = []
    for item in cast("Sequence[object]", raw):
        if not isinstance(item, Mapping):
            raise ValueError("each node must be a mapping")
        data = dict(cast("Mapping[str, Any]", item))
        props = dict(cast("Mapping[str, Any]", data.get("props") or {}))
        if props.get("kind") == "any":
            props["kind"] = any_kind
        if props.get("colour") == "any":
            props["colour"] = any_colour
        data["props"] = props
        kind = data.get("type")
        if data.get("size") is None:
            data["size"] = _DEFAULT_SIZE.get(str(kind), 80.0)
        if kind == "line" and data.get("at") is None:
            data["at"] = (0, 0)
        drafts.append(_Draft(data, unit_cm))
    by_id = {d.node.id: d for d in drafts}

    def depth(d: _Draft) -> int:
        seen: set[str] = set()
        parent = d.node.in_
        while parent in by_id and parent not in seen:
            seen.add(parent)
            parent = by_id[parent].node.in_
        return len(seen)

    groups: dict[str | None, list[_Draft]] = {}
    for d in sorted(drafts, key=depth):  # stable: parents are placed before their contents
        groups.setdefault(d.node.in_, []).append(d)
    for parent_id, members in groups.items():
        fixed = [d for d in members if d.placed]
        todo = [d for d in members if not d.placed]
        if not todo:
            continue
        parent = by_id.get(parent_id) if parent_id is not None else None
        if parent_id is not None and parent is None:
            raise ValueError(f"unknown node {parent_id}")
        if parent is not None and parent.node.type == "balance":
            pans = balance_pans(parent.node)
            taken = len(fixed)
            if taken + len(todo) > 2:
                raise ValueError("a balance has two pans")
            for i, d in enumerate(todo, start=taken):
                d.put(pans[i], parent.node.size * 0.3)
            continue
        if parent is None:
            region: Box = (20, 20, view[0] - 20, view[1] - 20)
            how = layout
        else:
            region = _region(parent.node, unit_cm)
            how = parent.node.props.get("layout") or layout
        if how == "free":
            raise ValueError("a free layout needs at on every node")
        if how == "scatter":
            _scatter(todo, fixed, region, rng)
        else:
            _grid(todo, fixed, region, one_row=how == "row")
    scene = Scene.model_validate(
        {"viewBox": view, "unit_cm": unit_cm, "nodes": [d.node.model_dump(by_alias=True) for d in drafts]}
    )
    # A line's centre is the middle of its ends, which are only known once everything is placed.
    nodes = list(scene.nodes)
    for i, node in enumerate(nodes):
        if node.type == "line":
            (ax, ay), (bx, by) = _ends(scene, node)
            nodes[i] = node.model_copy(update={"at": (round((ax + bx) / 2, 1), round((ay + by) / 2, 1))})
    return scene.model_copy(update={"nodes": tuple(nodes)})


# ---------------------------------------------------------------- scene-count groups


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "item"


def from_groups(groups: Sequence[Mapping[str, Any]]) -> Scene:
    """A `scene-count` stimulus's groups (`[{"kind": "boat", "items": 3}]`) as a scene with exactly those counts: each
    group starts a new row of up to ten. Ids are `g<group>-<kind>-<n>`. No randomness; strata-react draws the same."""
    if not 1 <= len(groups) <= 8:
        raise ValueError("expected one to eight groups")
    nodes: list[dict[str, Any]] = []
    line = 0
    for g, group in enumerate(groups):
        kind, items = group.get("kind"), group.get("items")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("each group needs a kind")
        if type(items) is not int or not 0 <= items <= 20:
            raise ValueError("each group needs from 0 to 20 items")
        for i in range(items):
            row, col = divmod(i, 10)
            nodes.append(
                {
                    "id": f"g{g + 1}-{_slug(kind)[:24]}-{i + 1}",
                    "type": "object",
                    "at": (68 + 96 * col, 68 + 96 * (line + row) + 24 * g),
                    "size": 80,
                    "props": {"kind": kind},
                }
            )
        line += math.ceil(items / 10)
    height = max(700, 40 + 96 * line + 24 * len(groups))
    return Scene.model_validate({"viewBox": (1000, height), "nodes": nodes})


# ---------------------------------------------------------------- answer leaks


_UNITS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _words(n: int) -> str | None:
    if 0 <= n < 20:
        return _UNITS[n]
    if 20 <= n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens - 2] + (f"-{_UNITS[unit]}" if unit else "")
    return "one hundred" if n == 100 else None


def answer_leaks(texts: Sequence[str], answers: Sequence[object]) -> list[str]:
    """The answers that appear in any of the texts, as a whole word or number ("7" and "seven" for 7)."""
    found: list[str] = []
    joined = " \n ".join(texts).lower().replace(" and ", " ")
    for answer in answers:
        if isinstance(answer, bool) or answer is None:
            continue
        forms = [str(answer).strip().lower()]
        if isinstance(answer, int):
            word = _words(answer)
            if word:
                forms += [word, word.replace("-", " ")]
        # A digit form must not sit inside a longer number ("7" in "17" or "7.5"); a word not inside "twenty-seven".
        if any(f and re.search(rf"(?<![\w-])(?<!\d\.){re.escape(f)}(?![\w-])(?!\.\d)", joined) for f in forms):
            found.append(str(answer))
    return found


def check_alt(scene: Scene, alt: str, answers: Sequence[object], instruction: str = "") -> list[str]:
    """Why the words around a picture are not safe: no alt text, or an answer in the alt, a label or the instruction."""
    issues: list[str] = []
    if not alt.strip():
        issues.append("alt text is empty")
    texts = [alt, instruction]
    for node in scene.nodes:
        text = node.props.get("text") if node.type == "label" else node.props.get("label")
        if isinstance(text, str):
            texts.append(text)
        if node.type == "grid":
            cells = cast("list[list[str | None]]", node.props.get("cells") or [])
            texts += [c for row in cells for c in row if c]
    issues += [f"the answer {a} is written in the scene's words" for a in answer_leaks(texts, answers)]
    return issues


def scene_stimulus(scene: Scene, instruction: str, alt: str, answers: Sequence[object] = ()) -> dict[str, Any]:
    """The `picture_scene` stimulus; `ValueError` if the words give an answer away or the drawing is faulty."""
    issues = check_alt(scene, alt, answers, instruction) + layout_problems(scene)
    if issues:
        raise ValueError("; ".join(issues))
    return {"kind": "picture_scene", "instruction": instruction, "scene": scene.to_dict(), "alt": alt}
