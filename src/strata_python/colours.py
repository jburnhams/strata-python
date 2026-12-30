"""Customisable colours of an asset: its parts, what each may be, and repainting an SVG or a GLB.

An asset's file never changes. A caller names colours, `resolve` checks them against what the asset's parts permit, and
a repainted copy is derived, cached under `key`. A part is a family of shades around one base (`default`): the whole
family is moved in OKLCh, so shadows and highlights follow the new colour. Grouping by shade is not always enough (a
coat's buttons can share a shade with its shadows), so a part may also claim shapes by their position in the file.

Which words mean which colours ("navy", "gray") is the caller's, passed as `names`: the vocabulary belongs to
strata-taxonomy, not to this library. Standard library and pydantic only, except that repainting a patch of a model's
texture (`Part.swatches`) needs Pillow, which the `model3d` extra brings."""

import io
import json
import math
import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, Field, field_validator, model_validator

from strata_python.contracts import ApiModel
from strata_python.film_looks import linear_to_srgb, oklab_to_srgb, srgb_to_linear, srgb_to_oklab

_HEX = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\Z")
# The elements `Part.shapes` counts, in document order. Stops are not shapes: a gradient is repainted by its shades.
# Comments and CDATA come first so that what is inside them is neither counted nor repainted.
_TAG = re.compile(
    r"<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>|<(?:[A-Za-z]+:)?([A-Za-z][\w-]*)\b(?:[^<>\"']|\"[^\"]*\"|'[^']*')*>"
)
_DRAWN = frozenset(("rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text", "use"))
# A paint as an attribute (fill="#abc") or in a style (fill:#abc).
_PAINT = re.compile(
    r"(?<![\w-])((?:fill|stroke|stop-color)\s*(?:=\s*[\"']|:)\s*)(#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3}))(?![0-9a-fA-F])"
)
# Below this OKLCh chroma a colour is a grey, whose hue means nothing.
_GREY = 0.02
# How far apart in OKLab two colours can be and still go by one name: an emoji's red is not the list's red.
_SAME_NAME = 0.1


def hex_value(text: str) -> str:
    """`#rgb` or `#rrggbb` as lower-case `#rrggbb`; a ValueError for anything else."""
    value = text.strip()
    if not _HEX.match(value):
        raise ValueError(f"{text!r} is not a colour value such as #d32f2f.")
    if len(value) == 4:
        value = "#" + "".join(c * 2 for c in value[1:])
    return value.lower()


def _lch(value: str) -> tuple[float, float, float]:
    value = hex_value(value)
    r, g, b = (int(value[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lightness, a, b2 = srgb_to_oklab((r, g, b))
    return lightness, math.hypot(a, b2), math.degrees(math.atan2(b2, a)) % 360


def _from_lch(lightness: float, chroma: float, hue: float) -> str:
    rgb = oklab_to_srgb(lightness, chroma * math.cos(math.radians(hue)), chroma * math.sin(math.radians(hue)))
    return "#" + "".join(f"{round(min(1.0, max(0.0, c)) * 255):02x}" for c in rgb)


class Colour(ApiModel):
    """A set colour: the word for it and its value."""

    name: str
    value: str

    @field_validator("value")
    @classmethod
    def _value(cls, value: str) -> str:
        return hex_value(value)


class Range(ApiModel):
    """A band of colours in OKLCh: lightness 0 to 1, chroma from 0 (grey) to about 0.37, hue in degrees. A hue band may
    wrap through 0 (`(340, 20)` is reds). Greys pass any hue band: the chroma band says whether they are allowed."""

    name: str = ""
    lightness: tuple[float, float] = (0.0, 1.0)
    chroma: tuple[float, float] = (0.0, 0.4)
    hue: tuple[float, float] | None = None

    def holds(self, value: str) -> bool:
        lightness, chroma, hue = _lch(value)
        # A thousandth of slack, so a value on the edge survives being rounded to eight bits.
        if not self.lightness[0] - 0.001 <= lightness <= self.lightness[1] + 0.001:
            return False
        if not self.chroma[0] - 0.001 <= chroma <= self.chroma[1] + 0.001:
            return False
        if self.hue is None or chroma < _GREY:
            return True
        start, end = self.hue
        if end - start >= 360:
            return True
        return (hue - start) % 360 <= (end - start) % 360

    def describe(self) -> str:
        parts = [
            f"lightness {self.lightness[0]:.0%} to {self.lightness[1]:.0%}",
            f"chroma {self.chroma[0]:g} to {self.chroma[1]:g}",
        ]
        if self.hue is not None:
            parts.append(f"hue {self.hue[0]:g} to {self.hue[1]:g} degrees")
        text = ", ".join(parts)
        return f"{self.name} ({text})" if self.name else text


# A patch of a texture, as (left, top, right, bottom) fractions of its width and height: glTF's UV space.
Swatch = tuple[float, float, float, float]


class Part(ApiModel):
    """One colourable part. `default` is the base shade as drawn and `shades` the others that move with it. `shapes`
    are positions (from 0, over the file's drawn elements) that belong to this part whatever their shade; in a GLB, a part is its `materials`, by name, or,
    with `swatches`, only those patches of the textures they are painted from (packs often colour a whole model from
    one atlas, a patch for each colour). What it may be: any of `colours`, anything inside one of `ranges`, or, with `any_colour`, anything."""

    id: str
    default: str
    main: bool = False
    colours: list[Colour] = Field(default_factory=list[Colour])
    ranges: list[Range] = Field(default_factory=list[Range])
    any_colour: bool = False
    shades: list[str] = Field(default_factory=list[str])
    shapes: list[int] = Field(default_factory=list[int])
    materials: list[str] = Field(default_factory=list[str])
    swatches: list[Swatch] = Field(default_factory=list[Swatch])
    # Says a GLB's vertex colours are shading over these materials (veins, darker rims, one leaf's own cast), so
    # changing the material's colour under them is what is wanted. The colour asked for is then the unshaded one.
    shaded: bool = False

    @model_validator(mode="after")
    def _patches(self) -> "Part":
        if any(not (0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1) for u0, v0, u1, v1 in self.swatches):
            raise ValueError("A swatch is (left, top, right, bottom), each from 0 to 1.")
        if self.swatches and not self.materials:
            raise ValueError("Swatches need the materials whose textures they are in.")
        return self

    @field_validator("default")
    @classmethod
    def _default(cls, value: str) -> str:
        return hex_value(value)

    @field_validator("shades")
    @classmethod
    def _shades(cls, values: list[str]) -> list[str]:
        return [hex_value(v) for v in values]

    def allows(self, value: str) -> bool:
        value = hex_value(value)
        return (
            self.any_colour
            or value == self.default
            or any(c.value == value for c in self.colours)
            or any(r.holds(value) for r in self.ranges)
        )

    def describe(self) -> str:
        if self.any_colour:
            return "any colour, by name or value"
        said = [f"{c.name} ({c.value})" for c in self.colours]
        said += [f"a value within {r.describe()}" for r in self.ranges]
        return ", ".join(said) if said else "only its own colour"


class ColourRequest(BaseModel):
    """A request's colours, already read from any words: one for the main part and any for named parts. Each is a
    colour's name or a `#` value."""

    main: str | None = None
    parts: dict[str, str] = Field(default_factory=dict[str, str])

    def asked(self) -> dict[str | None, str]:
        """What `resolve` takes."""
        out: dict[str | None, str] = {**self.parts}
        if self.main is not None:
            out[None] = self.main
        return out


class Offer(ApiModel):
    """How an asset can be a colour: `value` is what to ask for, and `as_drawn` that it needs no repainting."""

    part: str
    value: str
    as_drawn: bool


class ColourError(ValueError):
    """Colours that cannot be given. `problems` has one sentence each, naming what is allowed instead. A ValueError, so
    a route answers 400 with the sentences."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__(" ".join(self.problems))


def check_parts(parts: Sequence[Part]) -> None:
    """Refuse a declaration that could repaint one thing two ways."""
    ids = [p.id for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError("Two parts have the same id.")
    if sum(p.main for p in parts) > 1:
        raise ValueError("Only one part can be the main one.")
    shades = [s for p in parts for s in {p.default, *p.shades}]
    if len(set(shades)) != len(shades):
        raise ValueError("Two parts claim the same shade; give one of them its shapes instead.")
    shapes = [s for p in parts for s in set(p.shapes)]
    if len(set(shapes)) != len(shapes):
        raise ValueError("Two parts claim the same shape.")
    # Parts may share a material only by each taking its own patches of the texture.
    claims = [(m, p) for p in parts for m in set(p.materials)]
    for i, (material, one) in enumerate(claims):
        for other_material, other in claims[i + 1 :]:
            if material != other_material:
                continue
            if not one.swatches or not other.swatches:
                raise ValueError("Two parts claim the same material.")
            if any(_overlap(a, b) for a in one.swatches for b in other.swatches):
                raise ValueError("Two parts claim the same patch of a texture.")


def _overlap(a: Swatch, b: Swatch) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _value_for(part: Part, asked: str, names: Mapping[str, str]) -> str | None:
    """The value a request's word or value means for this part: the part's own name for it first ("gold" on a coin is
    that coin's gold), then the shared words. None: not a colour anyone here knows."""
    if asked.strip().startswith("#"):
        return hex_value(asked) if _HEX.match(asked.strip()) else None
    word = " ".join(asked.casefold().split())
    for colour in part.colours:
        if colour.name.casefold() == word:
            return colour.value
    return next((hex_value(v) for k, v in names.items() if k.casefold() == word), None)


def resolve(
    parts: Sequence[Part], asked: Mapping[str | None, str], names: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The value each part named in `asked` gets, by part id. The key None means the main part, and each value is a
    colour's name or a `#` value. Every request that cannot be met is reported together, never substituted."""
    by_id = {p.id: p for p in parts}
    main = next((p for p in parts if p.main), None)
    offered = ", ".join(by_id) or "none"
    out: dict[str, str] = {}
    problems: list[str] = []
    for part_id, colour in asked.items():
        part = main if part_id is None else by_id.get(part_id)
        if part is None:
            what = "no main part to colour" if part_id is None else f"no colourable part {part_id!r}"
            problems.append(f"This has {what}; its parts are: {offered}.")
            continue
        value = _value_for(part, colour, names or {})
        if value is None:
            problems.append(f"{colour!r} is not a known colour; {part.id} takes {part.describe()}.")
        elif not part.allows(value):
            problems.append(f"{part.id} cannot be {colour}; it takes {part.describe()}.")
        elif out.setdefault(part.id, value) != value:
            problems.append(f"{part.id} was asked for in two colours.")
    if problems:
        raise ColourError(problems)
    return out


def _apart(one: str, other: str) -> float:
    (l1, c1, h1), (l2, c2, h2) = _lch(one), _lch(other)
    across = 2 * c1 * c2 * (1 - math.cos(math.radians(h1 - h2)))
    return math.sqrt((l1 - l2) ** 2 + (c1 - c2) ** 2 + across)


def offers(
    parts: Sequence[Part], colour: str, names: Mapping[str, str] | None = None, part: str | None = None
) -> Offer | None:
    """Whether an asset is, or can be made, `colour` (a name or a `#` value) in its main part, or in `part`: for
    filtering a library, where "red things" includes what could be red. None when it cannot."""
    found = next((p for p in parts if (p.main if part is None else p.id == part)), None)
    if found is None:
        return None
    value = _value_for(found, colour, names or {})
    if value is None:
        return None
    if _apart(found.default, value) <= _SAME_NAME:
        return Offer(part=found.id, value=found.default, as_drawn=True)
    if found.allows(value):
        return Offer(part=found.id, value=value, as_drawn=False)
    # A set colour under another name ("scarlet" for red): offer the nearest, so asking for that value succeeds.
    near = min(found.colours, key=lambda c: _apart(c.value, value), default=None)
    if near is not None and _apart(near.value, value) <= _SAME_NAME:
        return Offer(part=found.id, value=near.value, as_drawn=False)
    return None


def key(parts: Sequence[Part], chosen: Mapping[str, str]) -> str:
    """One spelling of a choice, for a cache or an ETag beside the file's hash. A part left as drawn is left out."""
    defaults = {p.id: p.default for p in parts}
    return ",".join(f"{k}={v}" for k, v in sorted((k, hex_value(v)) for k, v in chosen.items()) if defaults.get(k) != v)


def shift(shade: str, base: str, target: str) -> str:
    """Where `shade` goes when its family's `base` becomes `target`: the same step lighter or darker, scaled into the
    room the target leaves, and the same strength of colour relative to the base."""
    lightness, chroma, _ = _lch(shade)
    base_lightness, base_chroma, _ = _lch(base)
    to_lightness, to_chroma, to_hue = _lch(target)
    if lightness >= base_lightness:
        room = 1.0 - base_lightness
        moved = to_lightness + ((lightness - base_lightness) / room * (1.0 - to_lightness) if room > 1e-6 else 0.0)
    else:
        moved = to_lightness * lightness / base_lightness
    # A grey base has no strength to be relative to.
    strength = to_chroma if base_chroma < _GREY else chroma / base_chroma * to_chroma
    return _from_lch(moved, strength, to_hue)


def recolour_svg(svg: str, parts: Sequence[Part], chosen: Mapping[str, str]) -> str:
    """`svg` with each chosen part repainted (`chosen` is what `resolve` returned). Only `#` paints are read. A
    ValueError when the parts no longer fit the file: a shade or shape they name is not in it."""
    check_parts(parts)
    changing = {p.id: hex_value(chosen[p.id]) for p in parts if p.id in chosen and hex_value(chosen[p.id]) != p.default}
    if not changing:
        return svg
    of_shade = {s: p for p in parts for s in (p.default, *p.shades)}
    of_shape = {i: p for p in parts for i in p.shapes}
    seen_shades: set[str] = set()
    count = 0

    def tag(match: re.Match[str]) -> str:
        nonlocal count
        if match[1] is None:  # a comment or CDATA
            return match[0]
        claimed = None
        if match[1] in _DRAWN:
            claimed = of_shape.get(count)
            count += 1

        def paint(found: re.Match[str]) -> str:
            shade = hex_value(found[2])
            part = claimed or of_shade.get(shade)
            # A shade found only on another part's claimed shape is not this part's.
            if claimed is None or of_shade.get(shade) is claimed:
                seen_shades.add(shade)
            if part is None or part.id not in changing:
                return found[0]
            return found[1] + shift(shade, part.default, changing[part.id])

        return _PAINT.sub(paint, match[0])

    out = _TAG.sub(tag, svg)
    for part in parts:
        missing = [s for s in part.shades if s not in seen_shades]
        if missing or any(i >= count or i < 0 for i in part.shapes):
            raise ValueError(f"The parts of this picture no longer fit it: {part.id} names what is not in the file.")
    return out


def read_glb(glb: bytes) -> tuple[dict[str, Any], bytes]:
    """A GLB's JSON document and everything after it; a ValueError for anything that is not a whole GLB."""
    bad = "This is not a GLB file."
    if len(glb) < 20:
        raise ValueError(bad)
    magic, version, total, length, kind = struct.unpack_from("<4sIII4s", glb)
    if magic != b"glTF" or version != 2 or kind != b"JSON" or total > len(glb) or 20 + length > total:
        raise ValueError(bad)
    try:
        document = json.loads(glb[20 : 20 + length])
    except ValueError as error:
        raise ValueError(bad) from error
    if not isinstance(document, dict):
        raise ValueError(bad)
    return cast("dict[str, Any]", document), glb[20 + length : total]


def _texture_image(document: dict[str, Any], material: dict[str, Any]) -> int | None:
    """Which image a material's base colour is painted from, if any."""
    pbr: dict[str, Any] = material.get("pbrMetallicRoughness") or {}
    texture: dict[str, Any] | None = pbr.get("baseColorTexture")
    if texture is None:
        return None
    try:
        held: dict[str, Any] = document["textures"][texture["index"]]
        extensions: dict[str, Any] = held.get("extensions") or {}
        webp: dict[str, Any] | None = extensions.get("EXT_texture_webp")
        return int((webp or held)["source"])  # the WebP is what a reader that knows it shows
    except (LookupError, TypeError, ValueError) as error:
        raise ValueError("A texture in this model names no picture.") from error


def _image_of(document: dict[str, Any], part: Part, pbr: dict[str, Any]) -> int:
    image = _texture_image(document, {"pbrMetallicRoughness": pbr})
    if image is None:
        raise ValueError(f"The parts of this model do not fit it: {part.id} has swatches but no texture.")
    if pbr.get("baseColorFactor", [1, 1, 1, 1])[:3] != [1, 1, 1]:
        raise ValueError(f"{part.id} has a tinted texture, so its colour cannot be changed yet.")
    return image


def _slots(node: object, path: str = "") -> Iterator[tuple[str, int]]:
    """Every texture a material uses, with where: any `...Texture` entry at any depth, so extensions count too."""
    if isinstance(node, dict):
        for key, value in cast("dict[str, Any]", node).items():
            here = f"{path}.{key}" if path else key
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                yield here, cast("dict[str, Any]", value)["index"]
            else:
                yield from _slots(cast("object", value), here)


def _images_of(document: dict[str, Any], texture: int) -> set[int]:
    """The pictures a texture names, the alternatives an extension offers included."""
    try:
        held: dict[str, Any] = document["textures"][texture]
        extensions: dict[str, Any] = held.get("extensions") or {}
        return {int(t["source"]) for t in (held, *extensions.values()) if "source" in t}
    except (LookupError, TypeError, ValueError) as error:
        raise ValueError("A texture in this model names no picture.") from error


def _claimed(document: dict[str, Any], image: int, painted: Sequence[tuple[Part, str]], parts: Sequence[Part]) -> None:
    """Refuse to repaint a picture that anything else reads: a material nobody declared, or any map other than a
    declared material's base colour (roughness, normals and glow are often packed in the same picture)."""
    declared = {m for p in parts if p.swatches for m in p.materials}
    for material in cast("list[dict[str, Any]]", document.get("materials", [])):
        for slot, texture in _slots(material):
            if image not in _images_of(document, texture):
                continue
            if material.get("name") not in declared:
                raise ValueError(f"{painted[0][0].id} shares its texture with a material that no part names.")
            if slot != "pbrMetallicRoughness.baseColorTexture":
                raise ValueError(f"{painted[0][0].id} shares its texture with a map that is not a colour ({slot}).")


def _repaint_image(document: dict[str, Any], rest: bytes, index: int, painted: Sequence[tuple[Part, str]]) -> bytes:
    """The binary chunk with image `index` repainted and appended, the document pointed at the new copy."""
    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover - the model3d extra brings it
        raise ValueError("Repainting a texture needs Pillow (strata-python[model3d]).") from error
    outside = "A texture of this model is not inside the file, so it cannot be repainted."
    try:
        view = document["bufferViews"][document["images"][index]["bufferView"]]
        start, length = view.get("byteOffset", 0), view["byteLength"]
        size, kind = struct.unpack_from("<I4s", rest)
        data = rest[8 : 8 + size]
        if kind != b"BIN\0" or view["buffer"] != 0 or start + length > len(data):
            raise ValueError(outside)
        with Image.open(io.BytesIO(data[start : start + length])) as held:
            webp = held.format == "WEBP"
            picture = held.convert("RGBA")
    except (LookupError, TypeError, struct.error, OSError, Image.DecompressionBombError) as error:
        raise ValueError(outside) from error
    for part, target in painted:
        # A texture holds far fewer colours than pixels, so each is moved once.
        moved: dict[bytes, bytes] = {}
        for u0, v0, u1, v1 in part.swatches:
            box = (
                round(u0 * picture.width),
                round(v0 * picture.height),
                round(u1 * picture.width),
                round(v1 * picture.height),
            )
            patch = picture.crop(box)
            pixels = patch.tobytes()
            out = bytearray()
            for i in range(0, len(pixels), 4):
                pixel = pixels[i : i + 4]
                if pixel not in moved:
                    to = shift("#" + pixel[:3].hex(), part.default, target)
                    moved[pixel] = bytes.fromhex(to[1:]) + pixel[3:]
                out += moved[pixel]
            picture.paste(Image.frombytes("RGBA", patch.size, bytes(out)), box[:2])
    written = io.BytesIO()
    # In the format it had: a texture that says its picture is WebP may not hold a PNG. Lossless, as the colour is exact.
    if webp:
        picture.save(written, "WEBP", lossless=True)
        _only_webp(document, index)
    else:
        picture.save(written, "PNG")
    body = written.getvalue()
    data += b"\0" * (-len(data) % 4)
    document["images"][index] = {
        **document["images"][index],
        "bufferView": len(document["bufferViews"]),
        "mimeType": "image/webp" if webp else "image/png",
    }
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(body)})
    data += body + b"\0" * (-len(body) % 4)
    document["buffers"][0]["byteLength"] = len(data)
    return struct.pack("<I4s", len(data), b"BIN\0") + data + rest[8 + size :]


def _only_webp(document: dict[str, Any], index: int) -> None:
    """Drop the older picture a texture keeps beside its WebP `index`, which would still be in the old colours."""
    for texture in cast("list[dict[str, Any]]", document["textures"]):
        extensions: dict[str, Any] = texture.get("extensions") or {}
        extension: dict[str, Any] = extensions.get("EXT_texture_webp") or {}
        if extension.get("source") == index and texture.pop("source", None) is not None:
            required: list[str] = document.setdefault("extensionsRequired", [])
            if "EXT_texture_webp" not in required:
                required.append("EXT_texture_webp")


def recolour_glb(glb: bytes, parts: Sequence[Part], chosen: Mapping[str, str]) -> bytes:
    """`glb` with each chosen part repainted: a new base colour for its materials, or, for a part with `swatches`,
    those patches of their textures moved to it, shading kept. Geometry and everything else is kept byte for byte; a
    repainted texture is appended. A whole material painted from a picture, or by vertex colours, is refused: both
    multiply the base colour, so tinting over them would not give the colour asked for. A part marked `shaded` says its
    vertex colours are only shading, and is tinted under them. A ValueError when the parts no
    longer fit the file or it is not a GLB."""
    check_parts(parts)
    changing = {p.id: hex_value(chosen[p.id]) for p in parts if p.id in chosen and hex_value(chosen[p.id]) != p.default}
    if not changing:
        return glb
    document, rest = read_glb(glb)
    materials: list[dict[str, Any]] = document.get("materials", [])
    # Which materials a mesh also colours corner by corner.
    vertex_coloured = {
        primitive.get("material")
        for mesh in document.get("meshes", [])
        for primitive in mesh.get("primitives", [])
        if "COLOR_0" in primitive.get("attributes", {})
    }
    # Patches to repaint, by the image they are in: parts that share a texture are painted into one copy.
    patches: dict[int, list[tuple[Part, str]]] = {}
    for part in parts:
        if part.id not in changing:
            continue
        found = [(i, m) for i, m in enumerate(materials) if m.get("name") in part.materials]
        if not part.materials or {m["name"] for _, m in found} != set(part.materials):
            raise ValueError(
                f"The parts of this model do not fit it: {part.id} names no material, or one not in the file."
            )
        for index, material in found:
            pbr: dict[str, Any] = material.get("pbrMetallicRoughness") or {}
            material["pbrMetallicRoughness"] = pbr
            if index in vertex_coloured and not part.shaded:
                raise ValueError(f"{part.id} has vertex colours, so its colour cannot be changed yet.")
            if part.swatches:
                image = _image_of(document, part, pbr)
                if (part, changing[part.id]) not in patches.setdefault(image, []):
                    patches[image].append((part, changing[part.id]))
                continue
            if "baseColorTexture" in pbr:
                raise ValueError(f"{part.id} is painted from a picture, so its colour cannot be changed yet.")
            factor: list[float] = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
            shade = "#" + "".join(f"{round(linear_to_srgb(c) * 255):02x}" for c in factor[:3])
            to = shift(shade, part.default, changing[part.id])
            pbr["baseColorFactor"] = [*(srgb_to_linear(int(to[i : i + 2], 16) / 255) for i in (1, 3, 5)), factor[3]]
    for image, painted in patches.items():
        _claimed(document, image, painted, parts)
        rest = _repaint_image(document, rest, image, painted)
    body = json.dumps(document, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body) + len(rest), len(body), b"JSON") + body + rest
