"""A library picture placed into a drawing by ref."""

import xml.etree.ElementTree as ET

import pytest

from strata_python.svg.drawing import Drawing, Shape
from strata_python.svg.render import render_svg_to_png

FOX = (
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 10 10" fill="#ff0000">'
    '<defs><linearGradient id="a"><stop stop-color="#00ff00"/></linearGradient><path id="p" d="M0 0h10v10H0z"/></defs>'
    '<use xlink:href="#p"/><rect width="5" height="5" fill="URL(#a)"/></svg>'
)


def placed(shape_id: str, ref: str = "#42") -> Shape:
    return Shape(id=shape_id, kind="picture", params={"ref": ref, "x": 10, "y": 10, "w": 40, "h": 40}, opacity=0.5)


def test_two_copies_keep_their_own_ids_and_draw():
    drawing = Drawing(width=100, height=100, pictures={"#42": FOX})
    drawing.add(placed("one"))
    drawing.add(placed("two"))
    svg = drawing.to_svg()
    ids = [e.get("id") for e in ET.fromstring(svg).iter() if e.get("id")]  # noqa: S314 - our own output
    assert len(ids) == len(set(ids))
    assert "url(#one.a)" in svg
    assert "#two.p" in svg
    assert 'fill="#ff0000"' in svg
    assert render_svg_to_png(svg).startswith(b"\x89PNG")


def test_a_size_stands_in_for_a_viewbox():
    plain = '<svg xmlns="http://www.w3.org/2000/svg" width="24px" height="12"><rect width="1" height="1"/></svg>'
    drawing = Drawing(width=100, height=100, shapes=[placed("one")], pictures={"#42": plain})
    assert 'viewBox="0 0 24 12"' in drawing.to_svg()


@pytest.mark.parametrize(
    ("source", "says"),
    [
        (None, "get it first"),
        ('<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>', "viewBox"),
        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><script/></svg>', "script"),
        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><style>rect{fill:red}</style></svg>', "style"),
        ('<svg viewBox="0 0 1 1">' + " " * 200_001 + "</svg>", "too large"),
    ],
)
def test_what_cannot_be_placed(source: str | None, says: str):
    drawing = Drawing(width=10, height=10, shapes=[placed("one")], pictures={} if source is None else {"#42": source})
    with pytest.raises(ValueError, match=says):
        drawing.to_svg()


def test_the_pictures_together_are_bounded():
    big = '<svg viewBox="0 0 1 1">' + " " * 199_000 + "</svg>"
    drawing = Drawing(width=10, height=10, shapes=[placed(f"s{i}") for i in range(6)], pictures={"#42": big})
    with pytest.raises(ValueError, match="together"):
        drawing.to_svg()


@pytest.mark.parametrize("params", [{"ref": "<x>"}, {"ref": "#1", "w": 0}])
def test_bad_parameters_are_refused(params: dict[str, object]):
    shape = Shape(id="one", kind="picture", params={"ref": "#1", "x": 0, "y": 0, "w": 1, "h": 1} | params)
    with pytest.raises(ValueError, match="picture needs"):
        Drawing(width=10, height=10).add(shape)
