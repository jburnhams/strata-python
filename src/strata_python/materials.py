"""Another material for a part of a model: what it looks like (`Look`), baked in as asked, or offered in the file with
`KHR_materials_variants` so a viewer can switch.

A look is factors only (colour, metal, roughness), which fits any model. Tiling textures need texture coordinates laid
out for them, which models painted from a colour atlas do not have. So a part defined by `swatches` is refused: its
material is shared with other parts, and replacing it would change them too. A textured material is replaced whole, the
new one keeping the old one's shape maps (normal, occlusion) and sidedness but not its painting."""

import copy
import json
import struct
from collections.abc import Mapping, Sequence
from typing import Any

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


def _painted_by(document: dict[str, Any], part: Part) -> list[tuple[dict[str, Any], int]]:
    """Every primitive drawn in one of the part's materials, with that material's index."""
    if part.swatches:
        raise ValueError(f"{part.id} is patches of a shared texture, so it cannot be given another material yet.")
    materials: list[dict[str, Any]] = document.get("materials", [])
    wanted = {i: m.get("name") for i, m in enumerate(materials) if m.get("name") in part.materials}
    if not part.materials or set(wanted.values()) != set(part.materials):
        raise ValueError(f"The parts of this model do not fit it: {part.id} names no material, or one not in the file.")
    return [
        (primitive, primitive["material"])
        for mesh in document.get("meshes", [])
        for primitive in mesh.get("primitives", [])
        if primitive.get("material") in wanted
    ]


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
    made: dict[tuple[int, str], int] = {}
    for part in parts:
        if part.id in chosen:
            for primitive, index in _painted_by(document, part):
                primitive["material"] = _added(document, made, index, chosen[part.id])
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
    made: dict[tuple[int, str], int] = {}
    for primitive, index in _painted_by(document, part):
        mappings = [{"material": _added(document, made, index, look), "variants": [i]} for i, look in enumerate(looks)]
        primitive.setdefault("extensions", {})[VARIANTS] = {"mappings": mappings}
    document.setdefault("extensions", {})[VARIANTS] = {"variants": [{"name": name} for name in names]}
    used: list[str] = document.setdefault("extensionsUsed", [])
    if VARIANTS not in used:
        used.append(VARIANTS)
    return _write(document, rest)
