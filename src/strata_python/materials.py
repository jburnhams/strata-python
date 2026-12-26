"""Another material for a part of a model: what it looks like (`Look`), baked in as asked, or offered in the file with
`KHR_materials_variants` so a viewer can switch.

A look is factors only (colour, metal, roughness), which fits any model. A textured material is replaced whole, the
new one keeping the old one's shape maps (normal, occlusion) and sidedness but not its painting. A part defined by
`swatches` shares its material with the rest of a colour atlas, so the triangles painted from its patches are first
moved into a primitive of their own; the vertices are shared and only the lists of corners are added to the file."""

import copy
import json
import struct
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import Field

from strata_python.colours import Part, check_parts, hex_value, read_glb
from strata_python.contracts import ApiModel
from strata_python.film_looks import srgb_to_linear

VARIANTS = "KHR_materials_variants"
_KEPT = ("normalTexture", "occlusionTexture", "doubleSided")


class Look(ApiModel):
    """How a material looks: `colour` is sRGB `#rrggbb`."""

    name: str = Field(min_length=1, max_length=60)
    colour: str
    metallic: float = Field(0.0, ge=0, le=1)
    roughness: float = Field(0.8, ge=0, le=1)


def _made(original: Mapping[str, Any], look: Look) -> dict[str, Any]:
    colour = hex_value(look.colour)
    rgb = [srgb_to_linear(int(colour[i : i + 2], 16) / 255) for i in (1, 3, 5)]
    return {
        **{key: copy.deepcopy(original[key]) for key in _KEPT if key in original},
        "name": look.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [*rgb, 1.0],
            "metallicFactor": look.metallic,
            "roughnessFactor": look.roughness,
        },
    }


# glTF component types: the struct letter, and what an integer is divided by when it stands for a fraction.
_TYPES = {5121: ("B", 255), 5123: ("H", 65535), 5125: ("I", 1), 5126: ("f", 1)}


class _Buffer:
    """The file's binary chunk, to read accessors from and append corner lists to."""

    def __init__(self, document: dict[str, Any], rest: bytes) -> None:
        self.document = document
        size, kind = struct.unpack_from("<I4s", rest) if len(rest) >= 8 else (0, b"")
        if kind != b"BIN\0":
            raise ValueError("This model's shape is not inside the file, so its patches cannot be told apart.")
        self.data = bytearray(rest[8 : 8 + size])
        self.after = rest[8 + size :]

    def read(self, index: int, width: int) -> list[tuple[float, ...]]:
        """Accessor `index` as tuples of `width` numbers."""
        try:
            accessor = self.document["accessors"][index]
            view = self.document["bufferViews"][accessor["bufferView"]]
            letter, whole = _TYPES[accessor["componentType"]]
            form = struct.Struct(f"<{width}{letter}")
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            stride = view.get("byteStride") or form.size
            divide = whole if accessor.get("normalized") else 1
            if "sparse" in accessor or view["buffer"] != 0:
                raise ValueError("This model stores its shape in a way patches cannot be read from.")
            return [
                tuple(v / divide for v in form.unpack_from(self.data, start + i * stride))
                for i in range(accessor["count"])
            ]
        except (LookupError, TypeError, struct.error) as error:
            raise ValueError("This model's shape is damaged.") from error

    def corners(self, numbers: Sequence[int]) -> int:
        """A new index accessor holding `numbers`."""
        self.data += b"\0" * (-len(self.data) % 4)
        packed = struct.pack(f"<{len(numbers)}I", *numbers)
        views: list[dict[str, Any]] = self.document["bufferViews"]
        views.append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(packed), "target": 34963})
        self.data += packed
        accessors: list[dict[str, Any]] = self.document["accessors"]
        accessors.append({"bufferView": len(views) - 1, "componentType": 5125, "count": len(numbers), "type": "SCALAR"})
        return len(accessors) - 1

    def rest(self) -> bytes:
        self.data += b"\0" * (-len(self.data) % 4)
        self.document["buffers"][0]["byteLength"] = len(self.data)
        return struct.pack("<I4s", len(self.data), b"BIN\0") + bytes(self.data) + self.after


def _split(buffer: _Buffer, primitive: dict[str, Any], uv_set: int, part: Part) -> tuple[dict[str, Any] | None, bool]:
    """The primitive drawing the part's patches of `primitive`, and whether it had to be added beside it. A triangle
    belongs to the patch its middle is painted from."""
    attributes: dict[str, int] = primitive.get("attributes", {})
    name = f"TEXCOORD_{uv_set}"
    if (
        primitive.get("mode", 4) != 4
        or name not in attributes
        or "KHR_draco_mesh_compression" in primitive.get("extensions", {})
    ):
        raise ValueError(f"{part.id} cannot be told apart in this model's shape, so it cannot take another material.")
    places = buffer.read(attributes[name], 2)
    numbers = (
        [int(n) for (n,) in buffer.read(primitive["indices"], 1)]
        if "indices" in primitive
        else list(range(len(places)))
    )
    inside: list[int] = []
    outside: list[int] = []
    if numbers and max(numbers) >= len(places):
        raise ValueError("This model's shape is damaged.")
    for i in range(0, len(numbers) - 2, 3):
        triangle = numbers[i : i + 3]
        u, v = (sum(places[n][axis] for n in triangle) / 3 % 1 for axis in (0, 1))
        claimed = any(left <= u < right and top <= v < bottom for left, top, right, bottom in part.swatches)
        (inside if claimed else outside).extend(triangle)
    if not inside:
        return None, False
    if not outside:
        return primitive, False
    taken = {**primitive, "indices": buffer.corners(inside)}
    if "extensions" in primitive:
        taken["extensions"] = copy.deepcopy(primitive["extensions"])
    primitive["indices"] = buffer.corners(outside)
    return taken, True


def _painted_by(document: dict[str, Any], buffer: "_Buffer | None", part: Part) -> list[tuple[dict[str, Any], int]]:
    """Every primitive drawn in one of the part's materials, with that material's index. For a part that is patches of
    a texture, the primitives are first divided so that these draw those patches and nothing else."""
    materials: list[dict[str, Any]] = document.get("materials", [])
    wanted = {i: m.get("name") for i, m in enumerate(materials) if m.get("name") in part.materials}
    if not part.materials or set(wanted.values()) != set(part.materials):
        raise ValueError(f"The parts of this model do not fit it: {part.id} names no material, or one not in the file.")
    found: list[tuple[dict[str, Any], int]] = []
    for mesh in cast("list[dict[str, Any]]", document.get("meshes", [])):
        for primitive in list(cast("list[dict[str, Any]]", mesh.get("primitives", []))):
            index: int | None = primitive.get("material")
            if index is None or index not in wanted:
                continue
            if not part.swatches:
                found.append((primitive, index))
                continue
            if buffer is None:  # the callers make one for any part with swatches
                raise ValueError("No shape to divide.")
            pbr: dict[str, Any] = materials[index].get("pbrMetallicRoughness") or {}
            texture: dict[str, Any] | None = pbr.get("baseColorTexture")
            if texture is None:
                raise ValueError(f"The parts of this model do not fit it: {part.id} has swatches but no texture.")
            if "KHR_texture_transform" in texture.get("extensions", {}):
                raise ValueError(f"{part.id} has a moved texture, so it cannot take another material.")
            taken, added = _split(buffer, primitive, texture.get("texCoord", 0), part)
            if taken is None:
                continue
            if added:
                mesh["primitives"].append(taken)
            found.append((taken, index))
    if part.swatches and not found:
        raise ValueError(f"The parts of this model do not fit it: nothing is painted from {part.id}'s patches.")
    return found


def _write(document: dict[str, Any], rest: bytes) -> bytes:
    body = json.dumps(document, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body) + len(rest), len(body), b"JSON") + body + rest


def _added(document: dict[str, Any], made: dict[tuple[int, str], int], index: int, look: Look) -> int:
    """The index of `look` made from material `index`, adding it once."""
    materials: list[dict[str, Any]] = document["materials"]
    if (index, look.name) not in made:
        materials.append(_made(materials[index], look))
        made[index, look.name] = len(materials) - 1
    return made[index, look.name]


def with_materials(glb: bytes, parts: Sequence[Part], chosen: Mapping[str, Look]) -> bytes:
    """`glb` with each chosen part drawn in its look. Geometry is kept byte for byte, and the old materials stay in the
    file for whatever else uses them. A ValueError when the parts do not fit the file."""
    check_parts(parts)
    if not chosen:
        return glb
    unknown = set(chosen) - {p.id for p in parts}
    if unknown:
        raise ValueError(f"This model has no part {', '.join(sorted(unknown))}.")
    document, rest = read_glb(glb)
    buffer = _Buffer(document, rest) if any(p.swatches and p.id in chosen for p in parts) else None
    made: dict[tuple[int, str], int] = {}
    for part in parts:
        if part.id in chosen:
            for primitive, index in _painted_by(document, buffer, part):
                primitive["material"] = _added(document, made, index, chosen[part.id])
    return _write(document, buffer.rest() if buffer else rest)


def with_material(glb: bytes, look: Look) -> bytes:
    """`glb` with everything in it made of `look`: for a model with no parts to name, such as one painted from a colour
    atlas. One material draws it all, so a baker finds one name to replace. Painted corner colours are left out, since
    glTF would multiply them into the new one."""
    document, rest = read_glb(glb)
    meshes = cast("list[dict[str, Any]]", document.get("meshes", []))
    primitives = [p for mesh in meshes for p in cast("list[dict[str, Any]]", mesh.get("primitives", []))]
    if not primitives:
        raise ValueError("There is nothing in this model to draw.")
    materials: list[dict[str, Any]] = document.setdefault("materials", [])
    # Shape maps belong to one material's unwrap, so they are only kept when there is only one.
    materials.append(_made(materials[0] if len(materials) == 1 else {}, look))
    if any(m.get("doubleSided") for m in materials):
        materials[-1]["doubleSided"] = True
    for primitive in primitives:
        primitive["material"] = len(materials) - 1
        primitive.get("attributes", {}).pop("COLOR_0", None)
    return _write(document, rest)


def with_variants(glb: bytes, part: Part, looks: Sequence[Look]) -> bytes:
    """`glb` offering `looks` for one part as `KHR_materials_variants`, one variant per look, drawn as before until a
    viewer picks one. The extension selects one variant for the whole file, so parts cannot be chosen independently."""
    names = [look.name for look in looks]
    if len(set(names)) != len(names):
        raise ValueError("Two looks have the same name.")
    document, rest = read_glb(glb)
    if VARIANTS in document.get("extensions", {}):
        raise ValueError("This model already offers variants.")
    buffer = _Buffer(document, rest) if part.swatches else None
    made: dict[tuple[int, str], int] = {}
    for primitive, index in _painted_by(document, buffer, part):
        mappings = [{"material": _added(document, made, index, look), "variants": [i]} for i, look in enumerate(looks)]
        primitive.setdefault("extensions", {})[VARIANTS] = {"mappings": mappings}
    document.setdefault("extensions", {})[VARIANTS] = {"variants": [{"name": name} for name in names]}
    used: list[str] = document.setdefault("extensionsUsed", [])
    if VARIANTS not in used:
        used.append(VARIANTS)
    return _write(document, buffer.rest() if buffer else rest)
