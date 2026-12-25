"""The formats a model can be written out as. An app lists `FORMATS` and calls `export`; a new format is a new module
and one entry here."""

import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field

from strata_python.model3d import obj, quake2
from strata_python.model3d.gltf import Glb
from strata_python.model3d.quake2 import Kind

NAME = re.compile(r"[a-z0-9_-]{1,24}")  # a folder and file name every system and engine takes


@dataclass(frozen=True)
class Options:
    """What to make. A format reads the ones that mean something to it (`Format.options`)."""

    name: str
    kind: Kind = "model"
    skin: str = "skin"
    height: float | None = None
    palette: bytes | None = None
    like: bytes | None = None
    clips: dict[str, str] = field(default_factory=dict[str, str])
    sounds: dict[str, list[bytes]] = field(default_factory=dict[str, list[bytes]])  # action -> takes, as WAV


@dataclass(frozen=True)
class Export:
    files: dict[str, bytes]  # by relative path
    notes: list[str]

    def zip(self) -> bytes:
        """One file of them all; the same files give the same bytes."""
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for path in sorted(self.files):
                info = zipfile.ZipInfo(path)  # a fixed date
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, self.files[path])
        return out.getvalue()


@dataclass(frozen=True)
class Format:
    name: str
    title: str
    options: tuple[str, ...]
    write: Callable[[Glb, Options], Export]


def _md2(model: Glb, o: Options) -> Export:
    request = quake2.Request(o.name, o.kind, o.skin, o.height, o.palette, o.like, o.clips, o.sounds)
    return Export(*quake2.convert(model, request))


def _obj(model: Glb, o: Options) -> Export:
    notes = ["The model as it stands: an OBJ holds no animation."] if model.animations else []
    return Export(obj.convert(model, o.name), notes)


FORMATS: dict[str, Format] = {
    f.name: f
    for f in (
        Format("md2", "Quake 2 model", ("kind", "skin", "height", "palette", "like", "clips", "sounds"), _md2),
        Format("obj", "Wavefront OBJ", (), _obj),
    )
}


def export(data: bytes, format: str, options: Options) -> Export:
    """A self-contained GLB (`gltf.pack` makes one) as `format`. ValueError says what is wrong with the request."""
    chosen = FORMATS.get(format)
    if chosen is None:
        raise ValueError(f"There is no format {format!r}; the formats are {', '.join(FORMATS)}.")
    for label, value in (("name", options.name), ("skin", options.skin)):
        if not NAME.fullmatch(value):
            raise ValueError(f"The {label} must be 1 to 24 of a-z, 0-9, - and _, not {value!r}.")
    if options.kind not in quake2.KINDS:
        raise ValueError(f"The kind must be one of {', '.join(quake2.KINDS)}, not {options.kind!r}.")
    if options.height is not None and not 1 <= options.height <= 4000:
        raise ValueError("The height must be from 1 to 4000 game units.")
    return chosen.write(Glb(data), options)
