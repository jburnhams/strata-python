"""Looks: ways of drawing a model (lamplit, watercolour, halftone...) that are data, so a server's still and a browser's
live view are the same picture. A look is a JSON file (its numbers, its passes, who to credit) and the WGSL those passes
run. `draw.Renderer` runs any of them here, on WebGPU without a browser; a web app runs the same two files.

    looks.names()                  # every look, in the order to show them
    looks.load("lamplit").title    # its words, collection and credit
    looks.text("lamplit.json")     # a file, as a server hands it to a browser
    looks.bundle()                 # all of them in one, so a page of looks is one download

    scene = prepare([Thing(glb)])                       # looks.scene, the [model3d] extra
    Renderer().draw(load("lamplit"), scene, 2048)       # looks.draw, the [looks] extra too

A new look is a JSON file in `data/`, with WGSL of its own or another look's under other numbers. Nothing in the
programs is about any one look."""

import copy
import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any

Number = float | tuple[float, ...]
Colour = tuple[float, float, float]
Json = dict[str, Any]

COLLECTIONS = (
    "Ours",
    "Print and pen",
    "Mosaic and pixels",
    "Film and screen",
    "Lens",
    "Colour",
    "Light",
    "Glass",
    "Made of",
    "Bent",
)
DATA = resources.files(__name__) / "data"
"""The looks' files; `LICENCES.txt` there has the notices the brought-in ones ask for."""


@dataclass(frozen=True)
class Credit:
    """Whose work a brought-in look is."""

    by: str
    licence: str
    source: str


@dataclass(frozen=True)
class Look:
    """One look. `numbers` are its settings, which its shader sees as constants."""

    name: str
    version: int  # raise it when the picture changes: a cached still is of one version
    title: str
    about: str
    collection: str
    ground: Colour  # what it is meant to stand on, sRGB from 0 to 1
    shader: tuple[str, ...]
    numbers: Mapping[str, Number]
    passes: tuple[Json, ...]
    credit: Credit | None = None
    over: str | None = None  # the look it is laid over, for one that works on a finished picture
    shape: str | None = None  # the pass that knows where the model is, for looks laid over this one

    def having(self, numbers: Mapping[str, Number]) -> "Look":
        """This look with some numbers changed. ValueError for one it has not got, or of another size."""
        numbers = {k: v[0] if isinstance(v, tuple) and len(v) == 1 else v for k, v in numbers.items()}
        for key, value in numbers.items():
            if key not in self.numbers:
                raise ValueError(f"{self.title} has no number called {key}.")
            if _width(value) != _width(self.numbers[key]):
                raise ValueError(f"{key} of {self.title} takes {_width(self.numbers[key])} numbers.")
        return replace(self, numbers={**self.numbers, **numbers})

    def code(self) -> str:
        """The whole shader: the numbers as constants, then the files."""
        return "".join(f"const {k} = {_word(v)};\n" for k, v in self.numbers.items()) + "\n".join(
            map(text, self.shader)
        )


def _number(value: float | list[float]) -> Number:
    return tuple(value) if isinstance(value, list) else value


def _width(value: Number) -> int:
    return len(value) if isinstance(value, tuple) else 1


def _word(value: Number) -> str:
    if isinstance(value, tuple):
        return f"vec{len(value)}f({', '.join(map(_word, value))})"
    return repr(float(value))


def text(file: str) -> str:
    """One of the looks' files by name (`lamplit.json`, `common.wgsl`). KeyError when there is none."""
    if not re.fullmatch(r"[a-z0-9-]+\.(json|wgsl)", file) or not (DATA / file).is_file():
        raise KeyError(f"No look has a file called {file}.")
    return (DATA / file).read_text(encoding="utf-8")


@functools.cache
def bundle() -> str:
    """Every file of every look as one JSON object, name to text, for a browser that shows many: one download, where a page
    of looks one file at a time is over a hundred. The same text until a look changes, so its hash can go in the URL."""
    files = sorted(f.name for f in DATA.iterdir() if f.name.endswith((".json", ".wgsl")))
    return json.dumps({f: text(f) for f in files}, ensure_ascii=False, separators=(",", ":"))


def load(name: str) -> Look:
    """The look called `name`. KeyError when there is none. Each caller gets its own copy, so changing one changes no other."""
    look = _read(name)
    return replace(look, numbers=dict(look.numbers), passes=copy.deepcopy(look.passes))


@functools.cache
def _read(name: str) -> Look:
    j: Json = json.loads(text(f"{name}.json"))
    credit = j.get("credit")
    ground: str = j["ground"]
    red, green, blue = (int(ground[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return Look(
        name=j["name"],
        version=j["version"],
        title=j["title"],
        about=j["about"],
        collection=j["collection"],
        ground=(red, green, blue),
        shader=tuple(j["shader"]),
        numbers={k: _number(v) for k, v in j["numbers"].items()},
        passes=tuple(j["passes"]),
        credit=Credit(credit["by"], credit["licence"], credit["from"]) if credit else None,
        over=j.get("over"),
        shape=j["gives"]["shape"] if "gives" in j else None,
    )


@functools.cache
def names() -> tuple[str, ...]:
    """Every look: collection by collection, the plain one first and the rest by title."""
    found = [load(f.name.removesuffix(".json")) for f in DATA.iterdir() if f.name.endswith(".json")]
    found.sort(key=lambda x: (COLLECTIONS.index(x.collection), x.name != "standard", x.title))
    return tuple(x.name for x in found)
