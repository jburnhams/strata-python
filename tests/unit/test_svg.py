"""strata_python.svg: the shapes layer, the safety guard and the deterministic render, moved from strata-agent."""

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageChops

from strata_python import svg
from strata_python.svg import Drawing, Shape, SvgValidationError, drawing, validate_and_measure_svg
from strata_python.svg.render import render_svg_to_png

FONT = Path(__file__).parent.parent / "data" / "fonts" / "Silkscreen-Regular.ttf"


def _rect(sid: str = "a", **params: float) -> Shape:
    return Shape(id=sid, kind="rect", params={"x": 0, "y": 0, "w": 10, "h": 10, **params}, fill="#000000")


def test_drawing_renders_every_kind_and_orders_by_z():
    d = Drawing(width=100, height=80, background="#ffffff")
    d.add(Shape(id="paper", kind="rect", params={"x": 5, "y": 5, "w": 90, "h": 70}, fill="#f0f0f0"))
    d.add(Shape(id="ball", kind="ellipse", params={"cx": 20, "cy": 20, "rx": 4, "ry": 4}, fill="#ff0000"))
    d.add(Shape(id="tri", kind="polygon", params={"points": [[0, 0], [10, 0], [5, 8]]}, fill="#00ff00"))
    d.add(Shape(id="curve", kind="path", params={"d": "M 0 0 L 10 10 Z"}, fill="#0000ff"))
    d.add(
        Shape(
            id="dots",
            kind="tile",
            params={
                "motif": {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 2, "ry": 2}},
                "origin": [10, 10],
                "a": [20, 0],
                "b": [0, 20],
                "clip": [0, 0, 100, 80],
            },
            fill="#aa0000",
        )
    )
    svg_text = d.to_svg()
    assert svg_text.startswith("<svg")
    assert "<use" in svg_text
    assert "clipPath" in svg_text
    assert validate_and_measure_svg(svg_text).element_count > 5
    assert [o["id"] for o in d.outline()] == ["paper", "ball", "tri", "curve", "dots"]
    d.edit("paper", {"z": "front"})
    assert d.outline()[-1]["id"] == "paper"
    assert d.next_id() not in {o["id"] for o in d.outline()}
    d.remove("ball")
    with pytest.raises(KeyError):
        d.find("ball")


@pytest.mark.parametrize(
    "shape",
    [
        Shape(id="x", kind="rect", params={"x": 0, "y": 0, "w": -1, "h": 3}, fill="#000000"),
        Shape(id="x", kind="rect", params={"x": 0, "y": 0, "w": 1, "h": 3}, fill="red"),
        Shape(id="1bad", kind="rect", params={"x": 0, "y": 0, "w": 1, "h": 3}, fill="#000000"),
        Shape(id="x", kind="path", params={"d": "M 0 0 <script>"}, fill="#000000"),
        Shape(id="x", kind="polygon", params={"points": [[0, 0], [1, "a"], [2, 2]]}, fill="#000000"),
        Shape(
            id="x",
            kind="tile",
            params={
                "motif": {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 1, "ry": 1}},
                "origin": [0, 0],
                "a": [1, 0],
                "b": [0, 1],
                "clip": [0, 0, 5000, 5000],
            },
            fill="#000000",
        ),
    ],
)
def test_drawing_refuses_invalid_shapes(shape: Shape):
    d = Drawing(width=100, height=80)
    with pytest.raises(ValueError, match=r"."):
        d.add(shape)
    assert d.shapes == []


def test_edit_validates_before_mutating():
    d = Drawing(width=100, height=80)
    d.add(_rect("a"))
    d.add(_rect("b"))
    with pytest.raises(ValueError, match=r"."):
        d.edit("a", {"fill": "#112233", "z": "sideways"})
    assert d.find("a").fill == "#000000"
    d.edit("a", {"dx": 3, "dy": 4, "fill": "#112233"})
    assert d.find("a").offset == (3.0, 4.0)
    assert d.find("a").fill == "#112233"
    with pytest.raises(ValueError, match=r"Unknown change"):
        d.edit("a", {"colour": "#000000"})
    with pytest.raises(ValueError, match=r"params must be an object"):
        d.edit("a", {"params": 3})


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("rect", {"x": 0, "y": 0, "w": 0, "h": 1}),
        ("rect", {"x": 0, "y": 0, "w": 1, "h": 1, "rx": -1}),
        ("ellipse", {"cx": 0, "cy": 0, "rx": 0, "ry": 1}),
        ("polygon", {"points": [[0, 0], [1, 1]]}),
        ("polygon", {"points": "no"}),
        ("path", {"d": ""}),
        ("path", {}),
        ("blob", {}),
        ("text", {"x": 0, "y": 0, "size": 0, "text": "cat"}),
        ("text", {"x": 0, "y": 0, "size": 500, "text": "cat"}),
        ("text", {"x": 0, "y": 0, "size": 10}),
        ("text", {"x": 0, "y": 0, "size": 10, "text": ""}),
        ("text", {"x": 0, "y": 0, "size": 10, "text": "<b>"}),
        ("text", {"x": 0, "y": 0, "size": 10, "text": "a_b"}),
        ("text", {"x": 0, "y": 0, "size": 10, "text": "x" * 41}),
        ("text", {"x": 0, "y": 0, "size": 10, "text": "cat", "anchor": "left"}),
    ],
)
def test_validate_geometry_names_what_is_wrong(kind: str, params: dict[str, Any]):
    with pytest.raises(ValueError, match=r"."):
        drawing.validate_geometry(kind, params)


def test_drawing_limits():
    d = Drawing(width=50, height=50)
    for i in range(drawing.MAX_SHAPES):
        d.add(_rect(f"s{i}"))
    with pytest.raises(ValueError, match=r"at most"):
        d.add(_rect("extra"))
    with pytest.raises(ValueError, match=r"already exists"):
        d.add(_rect("s0"))
    with pytest.raises(KeyError):
        d.edit("nope", {"fill": "#000000"})
    d.edit("s1", {"z": "back", "params": {"w": 9}, "stroke": "#111111", "stroke_width": 2})
    assert d.outline()[0]["id"] == "s1"
    d.edit("s2", {"z": 3})
    with pytest.raises(ValueError, match=r"."):
        d.edit("s2", {"params": {"w": -1}})


def test_scatter_draws_each_copy_and_refuses_bad_ones():
    motif = [
        {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 5, "ry": 6}},
        {"kind": "path", "params": {"d": "M 0 6 L 0 12"}, "fill": None, "stroke": "#333333", "stroke_width": 1},
    ]
    d = Drawing(width=60, height=60)
    points = [[10, 10], [30, 30, 1.5, "#ff0000"]]
    d.add(Shape(id="b", kind="scatter", params={"motif": motif, "points": points}, fill="#00ff00", opacity=0.5))
    out = d.to_svg()
    assert 'fill="#00ff00"' in out
    assert "translate(30 30) scale(1.5)" in out
    assert 'fill="#ff0000"' in out
    assert 'stroke="#333333"' in out
    rect = {"kind": "rect", "params": {"x": 0, "y": 0, "w": 1, "h": 1}, "stroke_width": -1}
    bad: list[dict[str, Any]] = [
        {"motif": [], "points": points},
        {"motif": {"kind": "tile"}, "points": points},
        {"motif": {"kind": "text", "params": {}}, "points": points},
        {"motif": motif, "points": []},
        {"motif": motif, "points": [[1]]},
        {"motif": motif, "points": [[1, 1, 0]]},
        {"motif": motif, "points": [[1, 1, 1, 7]]},
        {"motif": motif, "points": [[1, 1, 1, "red"]]},
        {"motif": [rect], "points": points},
    ]
    for params in bad:
        with pytest.raises(ValueError, match=r"."):
            drawing.validate_shape(Shape(id="x", kind="scatter", params=params))


def test_tile_motif_and_pitch_are_checked():
    motif = {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 1, "ry": 1}}
    base: dict[str, Any] = {"motif": motif, "origin": [0, 0], "a": [1, 0], "b": [0, 1], "clip": [0, 0, 5, 5]}
    for change in (
        {"motif": "no"},
        {"motif": {"kind": "rect", "params": {}}},
        {"a": [1, 1], "b": [2, 2]},
        {"clip": [0, 0, 0, 5]},
        {"clip": [0, 0]},
    ):
        with pytest.raises(ValueError, match=r"."):
            drawing.validate_shape(Shape(id="t", kind="tile", params={**base, **change}))


def test_a_text_shape_is_drawn_and_its_words_are_checked_against_the_labels():
    d = Drawing(width=120, height=60, font_family="Silkscreen")
    d.add(Shape(id="l1", kind="text", params={"x": 60, "y": 30, "size": 16, "text": "Root", "anchor": "middle"}))
    d.add(_text("l2", "Leaf"))
    out = d.to_svg()
    assert 'font-family="Silkscreen"' in out
    assert 'text-anchor="middle"' in out
    assert ">Root</text>" in out
    assert d.words() == ["Root", "Leaf"]
    assert d.unlisted_words(["root", "LEAF"]) == []
    assert d.unlisted_words(["Root"]) == ["Leaf"]
    validate_and_measure_svg(out)
    d.edit("l2", {"params": {"text": "Stem"}})
    assert d.words() == ["Root", "Stem"]
    with pytest.raises(ValueError, match=r"text needs 'text'"):
        d.edit("l2", {"params": {"text": "<x>"}})
    assert d.words() == ["Root", "Stem"]


def _text(sid: str, label: str) -> Shape:
    return Shape(id=sid, kind="text", params={"x": 5, "y": 55, "size": 12, "text": label})


def test_a_font_family_that_could_carry_markup_is_refused():
    d = Drawing(width=10, height=10, font_family='x"/><script')
    with pytest.raises(ValueError, match=r"font_family"):
        d.to_svg()


def test_svg_guard_measures_complexity_and_rejects_unsafe_inputs():
    good = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
        '<defs><clipPath id="c"><rect x="0" y="0" width="64" height="64"/></clipPath></defs>'
        '<g clip-path="url(#c)"><path d="M 4 4 L 60 60 C 40 20 20 40 4 4 Z"/>'
        '<circle cx="32" cy="32" r="10"/><use href="#x"/></g></svg>'
    )
    comp = validate_and_measure_svg(good)
    assert (comp.path_count, comp.primitive_count, comp.segment_count) == (1, 2, 6)
    assert (comp.group_count, comp.def_count, comp.use_count, comp.clip_mask_count) == (1, 1, 1, 1)
    assert comp.svg_bytes > 0
    assert comp.gzip_bytes > 0

    for bad in (
        "<svg><unclosed",
        "<html/>",
        "<svg><script>alert(1)</script></svg>",
        '<svg onload="alert(1)"/>',
        "<svg><foreignObject/></svg>",
        '<svg><image href="data:image/png;base64,AA=="/></svg>',
        '<svg><a href="https://example.com/x"/></svg>',
        '<svg><rect fill="url(http://evil/x)"/></svg>',
        "<svg>" + "<g>" * 70 + "</g>" * 70 + "</svg>",
        '<svg><style>@import "http://evil/x.css";</style></svg>',
        "<svg><style>.a { fill: url(https://evil/x) }</style></svg>",
        "<svg><rect fill=\"url('http://evil/x')\"/></svg>",
        '<svg><rect fill="url( http://evil/x)"/></svg>',
        '<svg><use href="//evil.example/x.svg#a"/></svg>',
        '<svg><use href="other.svg#a"/></svg>',
        '<svg><use xlink:href="/x.svg#a" xmlns:xlink="http://www.w3.org/1999/xlink"/></svg>',
        '<svg><rect fill="url(data:image/svg+xml;base64,AA==)"/></svg>',
    ):
        with pytest.raises(SvgValidationError):
            validate_and_measure_svg(bad)


def test_local_references_pass_the_guard_in_every_quoting():
    ok = (
        '<svg><defs><clipPath id="c"/></defs><rect clip-path="url(#c)" fill="url( \'#c\' )"/><use href="#c"/>'
        "<style>.a { fill: url(#c) }</style></svg>"
    )
    assert validate_and_measure_svg(ok).element_count == 6


def test_a_drawing_is_checked_when_written_not_only_when_built_up():
    bad_bg = Drawing(width=10, height=10, background='"><script>alert(1)</script>')
    with pytest.raises(ValueError, match=r"background must be a hex colour"):
        bad_bg.to_svg()
    smuggled = Drawing(
        width=10, height=10, shapes=[Shape(id="a", kind="rect", params={"x": 0, "y": 0, "w": -1, "h": 1})]
    )
    with pytest.raises(ValueError, match=r"rect needs w > 0"):
        smuggled.to_svg()
    injected = Drawing(
        width=10, height=10, shapes=[Shape(id="a", kind="path", params={"d": 'M 0 0"/><script/>'}, fill="#000000")]
    )
    with pytest.raises(ValueError, match=r"path needs 'd'"):
        injected.to_svg()
    twice = Drawing(width=10, height=10, shapes=[_rect("a"), _rect("a")])
    with pytest.raises(ValueError, match=r"its own id"):
        twice.to_svg()
    many = Drawing(width=10, height=10, shapes=[_rect(f"s{i}") for i in range(drawing.MAX_SHAPES + 1)])
    with pytest.raises(ValueError, match=r"at most"):
        many.to_svg()
    with pytest.raises(ValueError, match=r"width and a height"):
        Drawing(width=0, height=10).to_svg()


def test_a_drawing_owns_its_shapes():
    d = Drawing(width=10, height=10)
    mine = _rect("a")
    d.add(mine)
    mine.fill = '"><script/>'  # the caller changes theirs afterwards
    assert d.find("a").fill == "#000000"
    d.to_svg()


def test_polygon_points_and_tile_clips_are_bounded_and_finite():
    with pytest.raises(ValueError, match=r"3 to 2000"):
        drawing.validate_geometry("polygon", {"points": [[0, 0]] * (drawing.MAX_POINTS + 1)})
    drawing.validate_geometry("polygon", {"points": [[0, 0]] * drawing.MAX_POINTS})
    motif = {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 1, "ry": 1}}
    base: dict[str, Any] = {"motif": motif, "origin": [0, 0], "a": [10, 0], "b": [0, 10], "clip": [0, 0, 50, 50]}
    drawing.validate_shape(Shape(id="t", kind="tile", params=base))
    for clip in ([0, 0, float("nan"), 5], [0, 0, 5, float("inf")], [0, 0, "5", 5], [0, 0, True, 5]):
        with pytest.raises(ValueError, match=r"four finite numbers"):
            drawing.validate_shape(Shape(id="t", kind="tile", params={**base, "clip": clip}))
    # The area estimate passes (2500), but the margin-grown lattice has more: refused, never silently cut short.
    edge = {**base, "clip": [0, 0, 500, 500]}
    with pytest.raises(ValueError, match=r"the most is 2500"):
        drawing.validate_shape(Shape(id="t", kind="tile", params=edge))
    thin = {**base, "a": [0.01, 0], "b": [0, 100], "clip": [0, 0, 50, 50]}
    with pytest.raises(ValueError, match=r"too long and thin"):
        drawing.validate_shape(Shape(id="t", kind="tile", params=thin))


def test_unlisted_words_reads_labels_as_words():
    d = Drawing(width=100, height=50)
    d.add(_text("a", "Tree root"))
    d.add(_text("b", "Root."))
    assert d.unlisted_words(["tree", "root"]) == []
    assert d.unlisted_words(["Tree root"]) == []
    assert d.unlisted_words(["tree"]) == ["root", "Root."]


def _ink(png: bytes) -> int:
    """How many pixels are not white."""
    with Image.open(io.BytesIO(png)) as im:
        return sum(ImageChops.invert(im.convert("L")).histogram()[1:])


def test_render_is_exact_and_a_label_needs_a_font_given_to_it():
    d = Drawing(width=120, height=40, font_family="Silkscreen")
    d.add(_text("l", "Root"))
    d.edit("l", {"params": {"y": 30, "size": 24}, "fill": "#000000"})
    out = d.to_svg()
    assert render_svg_to_png(out, width=120, height=40) == render_svg_to_png(out, width=120, height=40)
    # No system fonts are ever loaded, so without a font the label draws nothing; with the file given it draws ink.
    assert _ink(render_svg_to_png(out, width=120, height=40)) == 0
    assert _ink(render_svg_to_png(out, width=120, height=40, font_files=[str(FONT)])) > 100

    box = Drawing(width=20, height=20)
    box.add(Shape(id="r", kind="rect", params={"x": 5, "y": 5, "w": 10, "h": 10}, fill="#ff0000"))
    png = render_svg_to_png(box.to_svg(), width=40, height=40)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert 0 < _ink(png) < 40 * 40
    small = Image.open(io.BytesIO(render_svg_to_png(box.to_svg(), width=30, height=30)))
    assert small.size == (30, 30)


def test_the_package_exports_what_its_docstring_names():
    assert {"Drawing", "Shape", "strip_svg_background", "validate_and_measure_svg", "SvgValidationError"} <= set(
        svg.__all__
    )


def test_strip_svg_background_and_transparent_png_render():
    with_flag = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
        '<rect data-bg="1" width="64" height="64" fill="#ffffff"/>'
        '<circle cx="32" cy="32" r="16" fill="#ff0000"/></svg>'
    )
    assert "data-bg" not in svg.strip_svg_background(with_flag)
    assert "<circle" in svg.strip_svg_background(with_flag)

    full_box = (
        '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect x="0" y="0" width="512" height="512" fill="#f1f8ff"></rect>'
        '<circle cx="256" cy="256" r="80" fill="#00aa00"/></svg>'
    )
    assert "<rect" not in svg.strip_svg_background(full_box)

    pct_box = '<svg xmlns="http://www.w3.org/2000/svg" width="100px" height="100px"><rect width="100%" height="100%" style="fill:#fff;stroke:none;"/><path d="M0 0"/></svg>'
    assert "<rect" not in svg.strip_svg_background(pct_box)

    shifted_vb = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-32 -32 64 64">'
        '<rect x="-32" y="-32" width="64" height="64" fill="#fff"/><circle r="10"/></svg>'
    )
    assert "<rect" not in svg.strip_svg_background(shifted_vb)

    for kept in (
        "not-an-svg",
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><circle cx="32" cy="32" r="10"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect x="4" y="0" width="64" height="64" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect x="25%" width="64" height="64" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" rx="10%" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" rx="8" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" stroke="#000" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" transform="scale(.5)" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" style="stroke:#000;fill:#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" style="transform:scale(.5);fill:#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-32 -32 64 64"><rect x="0" y="0" width="64" height="64" fill="#fff"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="32" height="64" fill="#fff"/></svg>',
    ):
        assert svg.strip_svg_background(kept) == kept

    assert (
        svg.strip_svg_background('<svg viewBox="0 0 10 10"><rect width="bad" height="10" fill="#fff"/></svg>').count(
            "<rect"
        )
        == 1
    )

    opaque = render_svg_to_png(with_flag, width=64, height=64)
    with Image.open(io.BytesIO(opaque)) as im:
        assert im.mode == "RGB"
        assert im.getpixel((0, 0)) == (255, 255, 255)

    for bg in (None, "transparent"):
        transp = render_svg_to_png(with_flag, width=64, height=64, background=bg, strip_background=True)
        with Image.open(io.BytesIO(transp)) as im:
            assert im.mode == "RGBA"
            assert im.getpixel((0, 0)) == (0, 0, 0, 0)
            assert im.getpixel((32, 32)) == (255, 0, 0, 255)

    resized = render_svg_to_png(with_flag, width=48, height=48, background=None, strip_background=True)
    with Image.open(io.BytesIO(resized)) as im:
        assert im.mode == "RGBA"
        assert im.size == (48, 48)


def test_a_non_string_motif_colour_is_refused_with_value_error():
    part = {"kind": "ellipse", "params": {"cx": 0, "cy": 0, "rx": 1, "ry": 1}}
    for bad in ({**part, "fill": 5}, {**part, "stroke": ["#000000"]}):
        with pytest.raises(ValueError, match="hex colour"):
            drawing.validate_shape(Shape(id="s", kind="scatter", params={"motif": bad, "points": [[1, 1]]}))
