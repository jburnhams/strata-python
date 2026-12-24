"""A drawing as an ordered list of named shapes, rendered to SVG.

Why shapes by id and not one SVG string: the redraw task builds a picture up in small steps, and each step must be
a change the run can name, undo alone and replay from the event ledger. A model that rewrites a whole SVG on every
step loses what it had already got right. The kinds are the few a flat redraw needs; a filled `polygon` and `path`
exist because the vectorise scene renderer draws `polyline` and `bezier` unfilled, so it cannot draw paper or a
flat block of colour (strata-agent's docs/still-redraw.md). A `text` is one short label, set in the drawing's
`font_family`, for a diagram that prints its words; `unlisted_words` checks them against a brief's labels. A `tile` is one motif placed on a lattice, so a wallpaper is a single
shape with a few numbers and not hundreds of traced dots. A `picture` is a whole SVG from elsewhere (a library's
fox), named by `ref` and set into a box.

Everything a model passes is validated here and refused with a sentence that says what to change (strata-agent's tool
semantics principle): colours are hex, numbers are finite, ids are plain words, and a path's
`d` may hold only path commands and numbers, so no value can inject markup into the SVG."""

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from html import escape
from typing import Any, Literal, cast

from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.svg.guard import validate_and_measure_svg

ShapeKind = Literal["rect", "ellipse", "polygon", "path", "tile", "scatter", "text", "picture"]
MotifKind = Literal["rect", "ellipse", "polygon", "path"]

# The most instances one tile may draw. A wallpaper of a few hundred dots is normal; a runaway pitch of 0.1 px
# would otherwise write millions of elements into one SVG.
MAX_TILE_INSTANCES = 2500
MAX_MOTIF_PARTS = 8
# Copies times the size of one copy: what the renderer has to walk, however compactly the SVG says it.
MAX_SCATTER_GEOMETRY = 4_000_000
MIN_SCALE = 0.05
# A placed picture is somebody else's whole SVG: bounded per picture and in all, so a drawing stays a sensible size.
MAX_PICTURE_BYTES = 200_000
MAX_PICTURES_BYTES = 1_000_000
MAX_SHAPES = 400
# A polygon is bounded like a path (20000 characters) and a scatter, so one shape cannot make the SVG, or a render, unbounded.
MAX_POINTS = 2000

_HEX = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
# A label is a few plain words: letters, digits, spaces and light punctuation, so nothing in it can be markup, and short
# enough that a diagram's labels stay one word or a short phrase (a long sentence is text the learner would have to read).
_LABEL = re.compile(r"^\w[\w ',.!?-]{0,39}$")
_FONT = re.compile(r"^[A-Za-z][A-Za-z0-9 -]{0,39}$")
MAX_TEXT_SIZE = 200.0
_REF = re.compile(r"^#?[A-Za-z0-9][A-Za-z0-9 ':._-]{0,119}$")
_URL_ID = re.compile(r"url\(\s*([\"']?)#([^)\"'\s]+)\1\s*\)", re.IGNORECASE)
_ANCHORS = ("start", "middle", "end")
_PATH_D = re.compile(r"^[MmZzLlHhVvCcSsQqTtAa0-9eE.,\s+\-]{1,20000}$")


def _empty_params() -> dict[str, Any]:
    return {}


def _empty_shapes() -> list["Shape"]:
    return []


class Shape(ApiModel):
    """One named, filled (and optionally stroked) shape."""

    id: str
    kind: ShapeKind
    params: dict[str, Any] = Field(default_factory=_empty_params)
    fill: str | None = "#808080"
    stroke: str | None = None
    stroke_width: float = 1.0
    opacity: float = 1.0
    # The traced part that made this shape, so tracing the part again replaces its own shapes and no others.
    part: str | None = None
    # A move is an offset, so every kind (a path or a tile included) moves the same way.
    offset: tuple[float, float] = (0.0, 0.0)


def _num(params: dict[str, Any], key: str, kind: str) -> float:
    value = params.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{kind} needs a finite number for {key!r}, got {value!r}.")
    return float(value)


def _pair(value: Any, what: str) -> tuple[float, float]:
    if (
        not isinstance(value, list | tuple)
        or len(cast(list[Any], value)) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v)
            for v in cast(list[Any], value)
        )
    ):
        raise ValueError(f"{what} must be a pair [x, y] of finite numbers, got {value!r}.")
    pair = cast(list[float], value)
    return float(pair[0]), float(pair[1])


def _points(params: dict[str, Any], kind: str) -> list[tuple[float, float]]:
    raw = params.get("points")
    if not isinstance(raw, list) or not 3 <= len(cast(list[Any], raw)) <= MAX_POINTS:
        raise ValueError(f"{kind} needs 'points': a list of 3 to {MAX_POINTS} [x, y] pairs.")
    return [_pair(p, f"{kind} point") for p in cast(list[Any], raw)]


def _check_colour(value: object, what: str) -> None:
    if value is not None and not (
        isinstance(value, str) and _HEX.match(value)
    ):  # a non-string must refuse, not raise TypeError
        raise ValueError(f"{what} must be a hex colour like '#c8b89a' (or null for none), got {value!r}.")


def validate_geometry(kind: str, params: dict[str, Any]) -> None:
    """Refuse geometry that cannot be drawn, with the sentence that says what to change."""
    if kind == "rect":
        for key in ("x", "y", "w", "h"):
            _num(params, key, "rect")
        if _num(params, "w", "rect") <= 0 or _num(params, "h", "rect") <= 0:
            raise ValueError("rect needs w > 0 and h > 0.")
        if "rx" in params and _num(params, "rx", "rect") < 0:
            raise ValueError("rect rx must be >= 0.")
    elif kind == "ellipse":
        for key in ("cx", "cy", "rx", "ry"):
            _num(params, key, "ellipse")
        if _num(params, "rx", "ellipse") <= 0 or _num(params, "ry", "ellipse") <= 0:
            raise ValueError("ellipse needs rx > 0 and ry > 0.")
    elif kind == "polygon":
        _points(params, "polygon")
    elif kind == "path":
        d = params.get("d")
        if not isinstance(d, str) or not _PATH_D.match(d):
            raise ValueError("path needs 'd': an SVG path string using only M L H V C S Q T A Z commands and numbers.")
    elif kind == "picture":
        for key in ("x", "y", "w", "h"):
            _num(params, key, "picture")
        if _num(params, "w", "picture") <= 0 or _num(params, "h", "picture") <= 0:
            raise ValueError("picture needs w > 0 and h > 0.")
        ref = params.get("ref")
        if not isinstance(ref, str) or not _REF.match(ref):
            raise ValueError("picture needs 'ref': the handle of a picture you were given, such as '#42'.")
    elif kind == "text":
        for key in ("x", "y", "size"):
            _num(params, key, "text")
        if not 0 < _num(params, "size", "text") <= MAX_TEXT_SIZE:
            raise ValueError(f"text size is the font size in pixels, above 0 and at most {MAX_TEXT_SIZE:g}.")
        label = params.get("text")
        if not isinstance(label, str) or not _LABEL.match(label) or "_" in label:
            raise ValueError(
                "text needs 'text': 1 to 40 characters of letters, digits, spaces and . , ' ! ? - (a short label)."
            )
        if params.get("anchor", "start") not in _ANCHORS:
            raise ValueError("text anchor must be 'start', 'middle' or 'end' (which end of the label sits at x).")
    else:
        raise ValueError(
            f"Unknown kind {kind!r}: use one of rect, ellipse, polygon, path, text, tile, scatter, picture."
        )


def motif_parts(motif: Any) -> list[dict[str, Any]]:
    """A scatter motif as a list of validated parts: one {kind, params, fill?, stroke?, stroke_width?}, or several."""
    raw = cast(list[Any], motif) if isinstance(motif, list) else [motif]
    if not 1 <= len(raw) <= MAX_MOTIF_PARTS:
        raise ValueError(f"A motif has 1 to {MAX_MOTIF_PARTS} parts.")
    parts: list[dict[str, Any]] = []
    for item in raw:
        part = cast(dict[str, Any], item) if isinstance(item, dict) else {}
        if part.get("kind") not in ("rect", "ellipse", "polygon", "path") or not isinstance(part.get("params"), dict):
            raise ValueError("Each motif part is {kind: rect|ellipse|polygon|path, params: {...}} drawn around (0, 0).")
        validate_geometry(str(part["kind"]), cast(dict[str, Any], part["params"]))
        _check_colour(part.get("fill"), "motif fill")
        _check_colour(part.get("stroke"), "motif stroke")
        if "stroke_width" in part and _num(part, "stroke_width", "motif") < 0:
            raise ValueError("motif stroke_width must be >= 0.")
        parts.append(part)
    return parts


def _validate_scatter(params: dict[str, Any]) -> None:
    size = sum(len(str(p["params"])) for p in motif_parts(params.get("motif")))
    points = params.get("points")
    if not isinstance(points, list) or not 1 <= len(cast(list[Any], points)) <= MAX_TILE_INSTANCES:
        raise ValueError(f"scatter needs 'points': 1 to {MAX_TILE_INSTANCES} of [x, y] or [x, y, scale, '#hex'].")
    if size * len(cast(list[Any], points)) > MAX_SCATTER_GEOMETRY:
        raise ValueError("That motif is too detailed for so many copies: simplify its path or draw fewer.")
    for item in cast(list[Any], points):
        point = cast(list[Any], item) if isinstance(item, list) else []
        if len(point) not in (2, 3, 4):
            raise ValueError("A scatter point is [x, y], [x, y, scale] or [x, y, scale, '#hex'].")
        _pair(point[:2], "scatter point")
        if len(point) > 2 and (
            isinstance(point[2], bool) or not isinstance(point[2], int | float) or not MIN_SCALE <= point[2] <= 10
        ):
            raise ValueError("A scatter point's scale is a number from 0.05 to 10.")
        if len(point) > 3:
            if not isinstance(point[3], str):
                raise ValueError("A scatter point's colour is a hex string.")
            _check_colour(point[3], "scatter point colour")


def _render_scatter(shape: Shape) -> str:
    """The motif once, and a `<use>` per copy: a part with no fill of its own inherits the copy's colour."""
    body = ""
    for part in motif_parts(shape.params["motif"]):
        tag, attrs = _geometry_attrs(str(part["kind"]), cast(dict[str, Any], part["params"]))
        if "fill" in part:
            attrs += f' fill="{part["fill"] or "none"}"'
        stroke = part.get("stroke", shape.stroke)
        if stroke:
            width = float(part.get("stroke_width", shape.stroke_width))
            attrs += f' stroke="{stroke}" stroke-width="{_f(width)}" stroke-linejoin="round" stroke-linecap="round"'
        body += f"<{tag} {attrs}/>"
    uses: list[str] = []
    for point in cast(list[list[Any]], shape.params["points"]):
        scale = float(point[2]) if len(point) > 2 else 1.0
        colour = str(point[3]) if len(point) > 3 else shape.fill or "none"
        size = f" scale({_f(scale)})" if scale != 1.0 else ""
        place = f"translate({_f(float(point[0]))} {_f(float(point[1]))}){size}"
        uses.append(f'<use href="#m_{shape.id}" transform="{place}" fill="{colour}"/>')
    opacity = f' opacity="{_f(shape.opacity)}"' if shape.opacity < 1 else ""
    return (
        f'<defs><g id="m_{shape.id}">{body}</g></defs>'
        f'<g id="{shape.id}"{opacity}{_transform(shape)}>{"".join(uses)}</g>'
    )


def validate_shape(shape: Shape) -> None:
    """Refuse a shape that cannot be drawn safely."""
    if not _ID.match(shape.id):
        raise ValueError(
            f"id {shape.id!r} must start with a letter and use only letters, digits, '_' and '-' (max 32)."
        )
    _check_colour(shape.fill, "fill")
    _check_colour(shape.stroke, "stroke")
    if not math.isfinite(shape.stroke_width) or shape.stroke_width < 0:
        raise ValueError("stroke_width must be a finite number >= 0.")
    if not math.isfinite(shape.opacity) or not 0 <= shape.opacity <= 1:
        raise ValueError("opacity must be between 0 and 1.")
    _pair(list(shape.offset), "offset")
    if shape.kind == "scatter":
        _validate_scatter(shape.params)
        return
    if shape.kind != "tile":
        validate_geometry(shape.kind, shape.params)
        return
    motif = shape.params.get("motif")
    if not isinstance(motif, dict):
        raise ValueError(
            "tile needs 'motif': {kind, params} drawn around (0, 0), e.g. {kind: 'ellipse', params: {cx: 0, cy: 0, rx: 5, ry: 6}}."
        )
    motif_d = cast(dict[str, Any], motif)
    motif_kind = motif_d.get("kind")
    motif_params = motif_d.get("params")
    if motif_kind not in ("rect", "ellipse", "polygon", "path") or not isinstance(motif_params, dict):
        raise ValueError("tile motif must be {kind: rect|ellipse|polygon|path, params: {...}}.")
    validate_geometry(str(motif_kind), cast(dict[str, Any], motif_params))
    a = _pair(shape.params.get("a"), "tile 'a' (first pitch vector)")
    b = _pair(shape.params.get("b"), "tile 'b' (second pitch vector)")
    _pair(shape.params.get("origin"), "tile 'origin'")
    clip = shape.params.get("clip")
    if not isinstance(clip, list) or len(cast(list[Any], clip)) != 4:
        raise ValueError("tile needs 'clip': [x, y, w, h], the area the lattice fills.")
    for v in cast(list[Any], clip):
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ValueError(f"tile 'clip' must be four finite numbers [x, y, w, h], got {clip!r}.")
    cx, cy, cw, ch = (float(v) for v in cast(list[float], clip))
    if cw <= 0 or ch <= 0:
        raise ValueError("tile clip needs w > 0 and h > 0.")
    cross = abs(a[0] * b[1] - a[1] * b[0])
    if cross < 1.0:
        raise ValueError("tile pitch vectors 'a' and 'b' must not be parallel (their cross product is under 1).")
    # Area of the clip over the area of one cell is how many instances there are, close enough to refuse a runaway.
    if cw * ch / cross > MAX_TILE_INSTANCES:
        raise ValueError(
            f"tile would draw about {int(cw * ch / cross)} motifs; the most is {MAX_TILE_INSTANCES}. Use a larger pitch or a smaller clip."
        )
    _ = (cx, cy)
    _tile_points(shape.params)  # the real count, margin included: refuses what the estimate above let through


def _bare(word: str) -> str:
    """A word as compared against a brief's labels: case folded, with punctuation at its ends removed."""
    return word.strip(".,!?'-").casefold()


def _f(v: float) -> str:
    text = f"{v:.2f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _geometry_attrs(kind: str, params: dict[str, Any]) -> tuple[str, str]:
    """The SVG tag and its geometry attributes for one primitive."""
    if kind == "text":  # drawn by _render_shape: its words are element content, not attributes
        raise ValueError("text has no geometry attributes.")
    if kind == "rect":
        rx = f' rx="{_f(float(params["rx"]))}"' if params.get("rx") else ""
        return "rect", (
            f'x="{_f(float(params["x"]))}" y="{_f(float(params["y"]))}" '
            f'width="{_f(float(params["w"]))}" height="{_f(float(params["h"]))}"{rx}'
        )
    if kind == "ellipse":
        return "ellipse", (
            f'cx="{_f(float(params["cx"]))}" cy="{_f(float(params["cy"]))}" '
            f'rx="{_f(float(params["rx"]))}" ry="{_f(float(params["ry"]))}"'
        )
    if kind == "polygon":
        pts = " ".join(f"{_f(x)},{_f(y)}" for x, y in _points(params, "polygon"))
        return "polygon", f'points="{pts}"'
    return "path", f'd="{params["d"]}"'


def _paint(shape: Shape) -> str:
    fill = shape.fill or "none"
    out = f'fill="{fill}"'
    if shape.stroke:
        out += f' stroke="{shape.stroke}" stroke-width="{_f(shape.stroke_width)}" stroke-linejoin="round" stroke-linecap="round"'
    if shape.opacity < 1:
        out += f' opacity="{_f(shape.opacity)}"'
    return out


def _transform(shape: Shape) -> str:
    dx, dy = shape.offset
    return f' transform="translate({_f(dx)} {_f(dy)})"' if dx or dy else ""


def _tile_points(params: dict[str, Any]) -> list[tuple[float, float]]:
    """Lattice points origin + i*a + j*b that land in the clip grown by the motif's reach."""
    ox, oy = _pair(params["origin"], "origin")
    ax, ay = _pair(params["a"], "a")
    bx, by = _pair(params["b"], "b")
    x, y, w, h = (float(v) for v in params["clip"])
    # Solve for the (i, j) range covering the clip's corners, then keep the points that are inside it.
    det = ax * by - ay * bx
    corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
    ijs = [(((cx - ox) * by - (cy - oy) * bx) / det, ((cy - oy) * ax - (cx - ox) * ay) / det) for cx, cy in corners]
    i0, i1 = math.floor(min(i for i, _ in ijs)) - 1, math.ceil(max(i for i, _ in ijs)) + 1
    j0, j1 = math.floor(min(j for _, j in ijs)) - 1, math.ceil(max(j for _, j in ijs)) + 1
    if (i1 - i0 + 1) * (j1 - j0 + 1) > 4 * MAX_TILE_INSTANCES:  # a long thin cell: a few instances, a huge search
        raise ValueError("tile pitch vectors are too long and thin for the clip: use a more square lattice.")
    pts: list[tuple[float, float]] = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            px, py = ox + i * ax + j * bx, oy + i * ay + j * by
            # A margin of one pitch keeps motifs that straddle the clip edge; the clip path trims them.
            margin = max(abs(ax) + abs(bx), abs(ay) + abs(by))
            if x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin:
                pts.append((px, py))
    if len(pts) > MAX_TILE_INSTANCES:
        raise ValueError(
            f"tile would draw {len(pts)} motifs; the most is {MAX_TILE_INSTANCES}. Use a larger pitch or a smaller clip."
        )
    return pts


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _render_picture(shape: Shape, source: str) -> str:
    """Another SVG as a nested `<svg>` in the box, scaled to fit with its shape kept. Its ids are prefixed with this
    shape's, so two copies (or two pictures that both call a gradient "a") do not take each other's paint."""
    validate_and_measure_svg(source)  # untrusted: no scripts, images or anything fetched
    root = ET.fromstring(source)  # noqa: S314 - validated just above
    view = root.get("viewBox")
    if view is None:
        size = [root.get(k, "").removesuffix("px") for k in ("width", "height")]
        if not all(re.fullmatch(r"\d+(\.\d+)?", v) for v in size):
            raise ValueError("A placed picture needs a viewBox, or a width and height in pixels.")
        view = f"0 0 {size[0]} {size[1]}"
    prefix = f"{shape.id}."  # no shape id holds a ".", so two placements can never make the same id
    for element in root.iter():
        if _local(element.tag) == "style":
            raise ValueError("A placed picture may not carry a <style> element: its rules would restyle the drawing.")
        element.tag = _local(element.tag)
        attributes = {_local(k): v for k, v in element.attrib.items()}
        element.attrib.clear()
        for name, value in attributes.items():
            if name == "id":
                value = prefix + value
            elif name == "href" and value.strip().startswith("#"):
                value = "#" + prefix + value.strip()[1:]
            element.set(name, _URL_ID.sub(lambda m: f"url(#{prefix}{m[2]})", value))
    # What the root itself paints (fill="none" on an outline icon) applies to everything inside, so it is kept.
    inherited = {
        k: v for k, v in root.attrib.items() if k not in ("x", "y", "width", "height", "viewBox", "id", "version")
    }
    outer = ET.Element("svg", inherited)
    p = shape.params
    for name, value in (("x", p["x"]), ("y", p["y"]), ("width", p["w"]), ("height", p["h"])):
        outer.set(name, _f(float(value)))
    outer.set("viewBox", view)
    outer.extend(list(root))
    opacity = f' opacity="{_f(shape.opacity)}"' if shape.opacity < 1 else ""
    return f'<g id="{shape.id}"{opacity}{_transform(shape)}>{ET.tostring(outer, encoding="unicode")}</g>'


def _render_shape(shape: Shape) -> str:
    sid = shape.id
    if shape.kind == "scatter":
        return _render_scatter(shape)
    if shape.kind == "text":
        p = shape.params
        return (
            f'<text id="{sid}" x="{_f(float(p["x"]))}" y="{_f(float(p["y"]))}" font-size="{_f(float(p["size"]))}" '
            f'text-anchor="{p.get("anchor", "start")}" {_paint(shape)}{_transform(shape)}>{escape(p["text"])}</text>'
        )
    if shape.kind != "tile":
        tag, attrs = _geometry_attrs(shape.kind, shape.params)
        return f'<{tag} id="{sid}" {attrs} {_paint(shape)}{_transform(shape)}/>'
    motif = cast(dict[str, Any], shape.params["motif"])
    tag, attrs = _geometry_attrs(str(motif["kind"]), cast(dict[str, Any], motif["params"]))
    x, y, w, h = (float(v) for v in shape.params["clip"])
    uses = "".join(f'<use href="#m_{sid}" x="{_f(px)}" y="{_f(py)}"/>' for px, py in _tile_points(shape.params))
    return (
        f'<defs><g id="m_{sid}" {_paint(shape)}><{tag} {attrs}/></g>'
        f'<clipPath id="c_{sid}"><rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"/></clipPath></defs>'
        f'<g id="{sid}" clip-path="url(#c_{sid})"{_transform(shape)}>{uses}</g>'
    )


class Drawing(ApiModel):
    """The shapes of one picture, bottom to top."""

    width: int
    height: int
    background: str = "#ffffff"
    # The family every `text` shape is set in: a renderer draws a label only in a font it has, so this names the one the
    # render is given (`render_svg_to_png(font_files=...)`), and defaults to the generic family a browser resolves.
    font_family: str = "sans-serif"
    shapes: list[Shape] = Field(default_factory=_empty_shapes)
    # The SVG behind each `picture` shape's `ref`. The host fills this from its library; a model only ever names a ref,
    # so it places a fox without reading or retyping one.
    pictures: dict[str, str] = Field(default_factory=dict)

    def to_svg(self) -> str:
        """The drawing as SVG. Everything that reaches the markup is checked here, not only when a shape is added, since
        a `Drawing` can be built with its shapes in it, or a shape changed after it was added, and neither goes through
        `add` or `edit`."""
        if not _FONT.match(self.font_family):
            raise ValueError(f"font_family must be a plain font name like 'Noto Sans', got {self.font_family!r}.")
        _check_colour(self.background, "background")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("a drawing needs a width and a height above 0.")
        if len(self.shapes) > MAX_SHAPES:
            raise ValueError(f"A drawing holds at most {MAX_SHAPES} shapes; merge or remove some.")
        ids = [s.id for s in self.shapes]
        if len(set(ids)) != len(ids):
            raise ValueError("Every shape in a drawing needs its own id.")
        for shape in self.shapes:
            validate_shape(shape)
        placed = {s.id: self._source(s) for s in self.shapes if s.kind == "picture"}
        if sum(len(source.encode()) for source in placed.values()) > MAX_PICTURES_BYTES:
            raise ValueError("The placed pictures are too large together; place fewer.")
        body = "".join(
            _render_picture(s, placed[s.id]) if s.kind == "picture" else _render_shape(s) for s in self.shapes
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'font-family="{self.font_family}" viewBox="0 0 {self.width} {self.height}">'
            f'<rect width="{self.width}" height="{self.height}" fill="{self.background}"/>{body}</svg>'
        )

    def _source(self, shape: Shape) -> str:
        source = self.pictures.get(str(shape.params["ref"]))
        if source is None:
            raise ValueError(f"There is no picture {shape.params['ref']!r} to place; get it first.")
        if len(source.encode()) > MAX_PICTURE_BYTES:
            raise ValueError(f"Picture {shape.params['ref']!r} is too large to place.")
        return source

    def words(self) -> list[str]:
        """The text of every `text` shape, in drawing order: what a person would read off the picture."""
        return [str(s.params["text"]) for s in self.shapes if s.kind == "text"]

    def unlisted_words(self, allowed: Iterable[str]) -> list[str]:
        """The words drawn that are not among `allowed` (a brief's labels). Each label is read as its words, compared
        without regard to case and with punctuation at a word's ends ignored, so "Tree root" is covered by `["tree",
        "root"]` or by `["Tree root"]`, and "Root." by "root". A word is reported as it was drawn."""
        ok = {w for a in allowed for w in map(_bare, a.split())}
        return [w for label in self.words() for w in label.split() if _bare(w) not in ok]

    def find(self, shape_id: str) -> Shape:
        for s in self.shapes:
            if s.id == shape_id:
                return s
        known = ", ".join(s.id for s in self.shapes[:20]) or "none yet"
        raise KeyError(f"There is no shape {shape_id!r}. Shapes: {known}.")

    def next_id(self) -> str:
        used = {s.id for s in self.shapes}
        n = len(self.shapes) + 1
        while f"s{n}" in used:
            n += 1
        return f"s{n}"

    def add(self, shape: Shape, *, at: int | None = None) -> None:
        shape = shape.model_copy(
            deep=True
        )  # the drawing owns its shapes: a caller's later change to theirs is not a change here
        validate_shape(shape)
        if any(s.id == shape.id for s in self.shapes):
            raise ValueError(f"A shape with id {shape.id!r} already exists; use edit_shape to change it.")
        if len(self.shapes) >= MAX_SHAPES:
            raise ValueError(f"A drawing holds at most {MAX_SHAPES} shapes; merge or remove some.")
        self.shapes.insert(len(self.shapes) if at is None else max(0, min(at, len(self.shapes))), shape)

    def remove(self, shape_id: str) -> None:
        self.find(shape_id)
        self.shapes = [s for s in self.shapes if s.id != shape_id]

    def edit(self, shape_id: str, changes: dict[str, Any]) -> None:
        """Apply `changes` to one shape: any of fill, stroke, stroke_width, opacity, params (merged key by key),
        dx and dy (a move), and z ('front', 'back' or an index). Nothing is changed unless the result is valid."""
        shape = self.find(shape_id)
        unknown = set(changes) - {"fill", "stroke", "stroke_width", "opacity", "params", "dx", "dy", "z", "recolour"}
        if unknown:
            raise ValueError(
                f"Unknown change(s) {sorted(unknown)}: use fill, stroke, stroke_width, opacity, params, dx, dy, z, recolour."
            )
        update: dict[str, Any] = {k: changes[k] for k in ("fill", "stroke", "stroke_width", "opacity") if k in changes}
        if "params" in changes:
            if not isinstance(changes["params"], dict):
                raise ValueError("params must be an object; its keys are merged into the shape's params.")
            update["params"] = {**shape.params, **cast(dict[str, Any], changes["params"])}
        if "dx" in changes or "dy" in changes:
            update["offset"] = (
                shape.offset[0] + float(changes.get("dx", 0)),
                shape.offset[1] + float(changes.get("dy", 0)),
            )
        if "recolour" in changes:
            swap = changes["recolour"]
            if shape.kind != "scatter" or not isinstance(swap, dict):
                raise ValueError("recolour is {old colour: new colour}, for a scatter shape (a traced pattern).")
            table = {str(k).lower(): str(v) for k, v in cast(dict[Any, Any], swap).items()}
            params = cast(dict[str, Any], update.get("params", shape.params))
            points = cast(list[list[Any]], params["points"])
            update["params"] = {
                **params,
                "points": [[*p[:3], table.get(str(p[3]).lower(), p[3])] if len(p) > 3 else p for p in points],
            }
            pending = cast("str | None", update.get("fill", shape.fill))
            if pending:
                update["fill"] = table.get(pending.lower(), pending)
        z = changes.get("z")
        if z is not None and z not in ("front", "back") and (isinstance(z, bool) or not isinstance(z, int)):
            raise ValueError("z must be 'front', 'back' or an integer position.")
        candidate = shape.model_copy(update=update)
        validate_shape(candidate)
        index = self.shapes.index(shape)
        self.shapes[index] = candidate
        if z is not None:
            self.shapes.pop(index)
            if z == "front":
                self.shapes.append(candidate)
            elif z == "back":
                self.shapes.insert(0, candidate)
            else:
                self.shapes.insert(max(0, min(z, len(self.shapes))), candidate)

    def outline(self) -> list[dict[str, Any]]:
        """A short listing for a tool answer: id, kind and paint, never the full geometry."""
        return [
            {"id": s.id, "kind": s.kind, "fill": s.fill, "stroke": s.stroke, "z": i} for i, s in enumerate(self.shapes)
        ]
