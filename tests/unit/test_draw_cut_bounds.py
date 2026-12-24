"""A template's bounds on the figures `strata.maths.draw_cut` draws for itself."""

import random

import pytest

from strata_python.maths import draw_cut as dc


@pytest.mark.parametrize("figure", ["square", "rectangle"])
@pytest.mark.parametrize("parts", [2, 3, 4])
def test_a_bounded_cut_is_the_figure_asked_and_can_be_done(figure: str, parts: int) -> None:
    params = dc.DrawCutGeneratorParams.model_validate({"task": "cut", "figure": figure, "parts": parts})
    for seed in range(20):
        q = dc.DrawCutGenerator().question(params, random.Random(seed))  # noqa: S311
        outline = q.items[0].outline
        assert isinstance(outline, tuple)
        width, height = outline[1][0] - outline[0][0], outline[2][1] - outline[1][1]
        assert (width == height) == (figure == "square")
        assert q.cut is not None
        assert q.cut.want is not None
        assert q.cut.want.parts == parts
        assert dc.check_draw_cut(q, dc.example_draw_cut(q)).correct


def test_a_bounded_shape_has_the_sides_asked() -> None:
    params = dc.DrawCutGeneratorParams(task="shape", sides=4)
    q = dc.DrawCutGenerator().question(params, random.Random(1))  # noqa: S311
    assert q.shape is not None
    assert q.shape.sides == 4
