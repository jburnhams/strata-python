"""Pictures as named shapes, drawn to SVG, checked and rendered the same way everywhere.

Moved here from strata-agent's redraw and vectorise tasks so a task that draws to a written brief (a lesson's diagram, a
story's scene) and a task that redraws from a picture share one drawing model. Nothing here calls a model or an agent.

- `Drawing` and `Shape` (`rect`, `ellipse`, `polygon`, `path`, `text`, `tile`, `scatter`): a drawing is an ordered list of
  shapes with ids, every change validated before it is made, so a step is small, named, replayable and undoable alone.
  `Drawing.to_svg()` writes the SVG; no value a caller passes can put markup into it.
- `validate_and_measure_svg`: the safety check for an untrusted SVG string (no scripts, event handlers, external
  references or runaway nesting) with its complexity measures.
- `strip_svg_background`: removes a leading full-canvas background `<rect>` without needing Pillow or `resvg-py`.
- `render_svg_to_png` (the `svg` extra: resvg-py and Pillow): the same pixels on every machine, system fonts never used.

Standard library and pydantic only, except `render`, which is imported by name."""

from strata_python.svg.bg import strip_svg_background
from strata_python.svg.drawing import (
    MAX_SHAPES,
    MAX_TEXT_SIZE,
    Drawing,
    Shape,
    ShapeKind,
    validate_geometry,
    validate_shape,
)
from strata_python.svg.guard import SvgComplexity, SvgValidationError, validate_and_measure_svg

__all__ = [
    "MAX_SHAPES",
    "MAX_TEXT_SIZE",
    "Drawing",
    "Shape",
    "ShapeKind",
    "SvgComplexity",
    "SvgValidationError",
    "strip_svg_background",
    "validate_and_measure_svg",
    "validate_geometry",
    "validate_shape",
]
