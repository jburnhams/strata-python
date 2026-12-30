"""Two-pass GLB asset normalization: generalize part materials first, then compress bespoke textures.

Pass 1 (`generalize_materials`) detects generic, tiling, or near-uniform materials via explicit
`material_hints` (e.g. `SemanticsLabelsAPI:material`), `*_tile_*` naming cues, or low pixel variance
(uniform RGBA albedo std, flat normals near `(128, 128, 255)`, uniform ORM, and uniform occlusion).
It replaces their textures with baked mean linear `baseColorFactor`, `metallicFactor`, and
`roughnessFactor` scalars, records `extras.strata_material`, prunes unreferenced images/textures/samplers
(preserving extension texture references) and unused `TEXCOORD_*`/`TANGENT` attributes, and leaves the
immutable master file untouched. When every material is generalized on a non-skinned mesh, the output
satisfies `detail.plain(doc) == True` (`gltf.is_plain_doc(doc)`).

Pass 2 (`compress_textures`) downsamples remaining bespoke textures into `512 / 1024 / 2048` tiers
based on each image's unwrapped world-space display span (`image_world_spans`, scaled by
`sqrt(max(w, h) / min(w, h))` for non-square textures) when `physical_size_m` is provided
(`<0.25 m -> 512`, `<1.0 m -> 1024`, else `2048`), falling back to `physical_size_m` when UVs are
missing/degenerate or using `max_texture_size` when `physical_size_m` is `None`. Caps are clamped by
`max_texture_size` (default `512` on `compress_textures` / `normalize_glb` unless raised, e.g. `2048`
in `usd.ingest_usd_hero`), with optional `max_texture_bytes` aggregate budget halving down to
`min_texture_size` (default `128`) from the pre-Pass-2 source so textures are never lossy-encoded twice.
By default (`texture_format="webp"`) it encodes
opaque and alpha albedos as lossy WebP via `EXT_texture_webp` and non-flat normal/ORM maps as lossless WebP;
with `texture_format="jpeg"` it encodes opaque albedo as JPEG and keeps alpha albedo and non-flat normal/ORM
maps as PNG, and with `texture_format="png"` everything is PNG. A picture that would grow is left as it is, unless
`convert=True` asks for every one in that format. Low-variance ORM (`metallicRoughnessTexture`) maps collapse to scalar metallic/roughness factors."""

# numpy and Pillow expose partial typing; array operations are annotated cleanly.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import copy
import io
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.model3d import gltf

Json = dict[str, Any]
TextureFormat = Literal["webp", "jpeg", "png"]
FEW_COLOURS = 256  # a sheet of flat colours, not a photograph: smaller without loss, and its edges stay clean
_FLAT_NORMAL = np.array([128.0, 128.0, 255.0], dtype=np.float64)


class NormalizationReport(ApiModel):
    """Structured summary of bytes saved and materials/textures rewritten."""

    bytes_before: int = Field(ge=0)
    bytes_after: int = Field(ge=0)
    stripped_materials: list[str] = Field(default_factory=list[str])
    resized_textures: list[str] = Field(default_factory=list[str])
    collapsed_orm: list[str] = Field(default_factory=list[str])
    now_plain: bool = False


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Normalized GLB bytes paired with its `NormalizationReport`."""

    glb: bytes
    report: NormalizationReport


_is_plain_doc = gltf.is_plain_doc


def texture_tier_for_size(physical_size_m: float | None, max_texture_size: int = 2048) -> int:
    """Pick a `512 / 1024 / 2048` texture cap from world-space display span in metres, clamped by `max_texture_size`.

    The span is typically computed per image by `image_world_spans` (adjusted for aspect ratio), or falls
    back to the object's bounding-box size in metres."""
    if max_texture_size < 16:
        raise ValueError(f"max_texture_size must be at least 16; got {max_texture_size}.")
    if physical_size_m is None:
        return max_texture_size
    if not math.isfinite(physical_size_m) or physical_size_m <= 0.0:
        raise ValueError(f"physical_size_m must be positive and finite; got {physical_size_m}.")
    if physical_size_m < 0.25:
        tier = 512
    elif physical_size_m < 1.0:
        tier = 1024
    else:
        tier = 2048
    return min(tier, max_texture_size)


def image_world_spans(
    doc: Json,
    binary: bytes,
    *,
    physical_size_m: float | None = None,
) -> dict[int, float]:
    """Compute each referenced image's unwrapped world-space span `sqrt(sum(A_3d) / sum(A_uv))` in metres.

    Walks drawn primitives in world space (including node transforms and skinning), respects each texture
    slot's `texCoord` and `KHR_texture_transform` overrides/scale, and deduplicates identical
    `(image, texCoord, scale)` bindings per primitive so packed maps referenced by multiple slots are
    counted once. When `physical_size_m` is given, 3D lengths are scaled so the model's longest bounding
    side matches `physical_size_m`. Returns `{}` if geometry cannot be parsed or is degenerate."""
    if physical_size_m is not None and (not math.isfinite(physical_size_m) or physical_size_m <= 0.0):
        raise ValueError(f"physical_size_m must be positive and finite; got {physical_size_m}.")
    try:
        model = gltf.Glb.from_parts(doc, binary)
    except gltf.ModelError:
        return {}
    if physical_size_m is None:
        length_scale = 1.0
    else:
        bbox_max = max(model.size)
        if not math.isfinite(bbox_max) or bbox_max <= 0.0:
            return {}
        length_scale = physical_size_m / bbox_max

    materials: list[Json] = doc.get("materials", [])
    area_3d: dict[int, float] = {}
    area_uv: dict[int, float] = {}

    for points, faces, prim in model.iter_drawn_primitives():
        mat_idx = prim.get("material")
        if mat_idx is None or not (0 <= int(mat_idx) < len(materials)):
            continue
        refs = _iter_texture_refs(materials[int(mat_idx)])
        if not refs:
            continue
        tri_p = points[faces]
        prim_a3d = float(
            (0.5 * np.linalg.norm(np.cross(tri_p[:, 1] - tri_p[:, 0], tri_p[:, 2] - tri_p[:, 0]), axis=1)).sum()
        )
        if not math.isfinite(prim_a3d) or prim_a3d <= 0.0:
            continue

        attrs: Json = prim.get("attributes", {})
        uv_area_cache: dict[int, float | None] = {}
        seen_bindings: set[tuple[int, int, float]] = set()
        for ref in refs:
            img_idx = _image_index_for_tex_ref(doc, ref)
            if img_idx is None:
                continue
            tex_coord = int(ref.get("texCoord", 0))
            uv_scale = 1.0
            ext = ref.get("extensions")
            if isinstance(ext, dict):
                khr = ext.get("KHR_texture_transform")
                if isinstance(khr, dict):
                    if "texCoord" in khr:
                        tex_coord = int(khr["texCoord"])
                    sc = khr.get("scale")
                    if isinstance(sc, (list, tuple)) and len(sc) >= 2:
                        uv_scale = abs(float(sc[0]) * float(sc[1]))
            if not math.isfinite(uv_scale) or uv_scale <= 0.0:
                continue
            binding = (img_idx, tex_coord, round(uv_scale, 9))
            if binding in seen_bindings:
                continue
            seen_bindings.add(binding)

            if tex_coord not in uv_area_cache:
                uv_acc = attrs.get(f"TEXCOORD_{tex_coord}")
                if uv_acc is None:
                    uv_area_cache[tex_coord] = None
                else:
                    try:
                        uv = model.numbers(int(uv_acc))
                    except (KeyError, IndexError, TypeError, ValueError, gltf.ModelError):
                        uv_area_cache[tex_coord] = None
                    else:
                        if uv.shape[0] != points.shape[0] or uv.shape[1] < 2:
                            uv_area_cache[tex_coord] = None
                        else:
                            tri_uv = uv[faces]
                            e1 = tri_uv[:, 1, :2] - tri_uv[:, 0, :2]
                            e2 = tri_uv[:, 2, :2] - tri_uv[:, 0, :2]
                            prim_auv = float((0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])).sum())
                            uv_area_cache[tex_coord] = prim_auv if math.isfinite(prim_auv) and prim_auv > 0.0 else None
            cached_auv = uv_area_cache[tex_coord]
            if cached_auv is None:
                continue
            area_3d[img_idx] = area_3d.get(img_idx, 0.0) + prim_a3d
            area_uv[img_idx] = area_uv.get(img_idx, 0.0) + cached_auv * uv_scale

    return {
        idx: math.sqrt(a3d / area_uv[idx]) * length_scale
        for idx, a3d in area_3d.items()
        if a3d > 0.0 and area_uv.get(idx, 0.0) > 1e-12
    }


def _total_image_bytes(doc: Json) -> int:
    views = doc.get("bufferViews", [])
    return sum(int(views[int(img["bufferView"])]["byteLength"]) for img in doc.get("images", []) if "bufferView" in img)


def _image_bytes(doc: Json, binary: bytes, image_idx: int) -> bytes:
    img = doc["images"][image_idx]
    view = doc["bufferViews"][img["bufferView"]]
    start = view.get("byteOffset", 0)
    end = start + view["byteLength"]
    return binary[start:end]


def _decode_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as loaded:
        if loaded.mode.startswith("I"):  # a 16-bit grey: Pillow would clip it to white, not scale it
            samples = np.asarray(loaded)
            grey = np.clip(np.rint(samples.astype(np.float64) / 257.0), 0, 255).astype(np.uint8)
            deep = Image.fromarray(grey).convert("RGB")
            clear = loaded.info.get("transparency")
            if clear is not None:  # the one value that is see-through, in the picture's own 16 bits
                deep.putalpha(Image.fromarray(np.where(samples == clear, 0, 255).astype(np.uint8)))
            return deep
        # A palette or a grey keeps its transparency beside the pixels, not in a band.
        alpha = "A" in loaded.getbands() or "transparency" in loaded.info
        return loaded.convert("RGBA" if alpha else "RGB").copy()


def _mime(raw: bytes) -> str:
    """What the bytes are, whatever the document calls them."""
    with Image.open(io.BytesIO(raw)) as loaded:
        return Image.MIME.get(loaded.format or "", "")


def _image_index_for_tex_ref(doc: Json, tex_ref: Json | None) -> int | None:
    if not isinstance(tex_ref, dict) or "index" not in tex_ref:
        return None
    tex_idx = int(tex_ref["index"])
    textures = doc.get("textures", [])
    if not (0 <= tex_idx < len(textures)):
        return None
    src = gltf.texture_source(textures[tex_idx])
    return src


def _is_flat_normal(img: Image.Image, threshold: float) -> bool:
    arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    diff = np.abs(arr - _FLAT_NORMAL).mean(axis=(0, 1))
    return float(diff.max()) <= threshold


def _srgb_array_to_linear(rgb: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


_SRGB_LUT: np.ndarray[Any, Any] = _srgb_array_to_linear(np.arange(256, dtype=np.float64) / 255.0)


def _albedo_stats(img: Image.Image) -> tuple[list[float], float]:
    rgba_u8 = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    rgb_mean = _SRGB_LUT[rgba_u8[..., :3]].mean(axis=(0, 1))
    alpha_mean = float(rgba_u8[..., 3].mean() / 255.0)
    rgba_std = float(rgba_u8.astype(np.float64).std(axis=(0, 1)).max())
    linear = [round(float(c), 4) for c in rgb_mean]
    return [*linear, round(alpha_mean, 4)], rgba_std


def _orm_stats(img: Image.Image) -> tuple[float, float, float]:
    """Return `(mean_roughness, mean_metallic, max_gb_std_255)` from glTF ORM (R=occ, G=rough, B=metal)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    rough_mean = float(rgb[..., 1].mean() / 255.0)
    metal_mean = float(rgb[..., 2].mean() / 255.0)
    gb_std = float(rgb[..., 1:3].std(axis=(0, 1)).max())
    return round(rough_mean, 4), round(metal_mean, 4), gb_std


def _occlusion_std(img: Image.Image) -> float:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    return float(rgb[..., 0].std())


def _lookup_label(mat_name: str, tex_name: str, labels: Mapping[str, str] | None) -> str | None:
    if not labels:
        return None
    for key in (mat_name, tex_name):
        if key and key in labels:
            return labels[key]
    low_mat = mat_name.lower()
    for label_key, tag in labels.items():
        if label_key.lower() == low_mat:
            return tag
    return None


def _infer_material_tag(mat_name: str, tex_name: str, hints: Mapping[str, str] | None) -> str | None:
    found = _lookup_label(mat_name, tex_name, hints)
    if found is not None:
        return found
    combined = f"{mat_name} {tex_name}".lower()
    if "_tile_" in combined or "tileable" in combined:
        for token in ("steel", "chrome", "metal", "plastic", "wood", "oak", "glass", "brick", "stone", "fabric"):
            if token in combined:
                return token
        return "generic"
    return None


def _has_alpha(img: Image.Image) -> bool:
    if img.mode != "RGBA":
        return False
    arr = np.asarray(img.getchannel("A"), dtype=np.uint8)
    return bool(arr.min() < 255)


def _encode_image(
    img: Image.Image,
    *,
    texture_format: TextureFormat,
    is_lossless: bool,
    jpeg_quality: int,
    webp_quality: int,
) -> tuple[bytes, str]:
    buf = io.BytesIO()
    if texture_format == "webp":
        mode = "RGBA" if _has_alpha(img) else "RGB"
        converted = img.convert(mode)
        if is_lossless:
            converted.save(buf, format="WEBP", lossless=True, method=4)
        else:
            converted.save(buf, format="WEBP", quality=webp_quality, method=4)
        return buf.getvalue(), "image/webp"
    if texture_format == "jpeg" and not is_lossless:
        img.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return buf.getvalue(), "image/jpeg"
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), "image/png"


def _iter_texture_refs(obj: Any) -> list[Json]:
    """Recursively locate every glTF textureInfo dict (`*Texture` keys) inside core slots and extensions."""
    found: list[Json] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                found.append(value)
            elif isinstance(value, (dict, list)):
                found.extend(_iter_texture_refs(value))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_iter_texture_refs(item))
    return found


def _prune_and_repack(
    doc: Json,
    old_binary: bytes,
    *,
    replacement_images: Mapping[int, tuple[bytes, str]] | None = None,
    strip_unused_texcoords: bool = True,
) -> tuple[Json, bytes]:
    """Rebuild bufferViews/binary chunk, dropping unreferenced images, textures, samplers, and unused UV attrs."""
    repl = replacement_images or {}
    used_tex_indices: set[int] = set()
    materials: list[Json] = doc.get("materials", [])
    textured_mat_indices: set[int] = set()
    for mid, mat in enumerate(materials):
        refs = _iter_texture_refs(mat)
        for ref in refs:
            used_tex_indices.add(int(ref["index"]))
        if refs:
            textured_mat_indices.add(mid)

    old_textures: list[Json] = doc.get("textures", [])
    old_images: list[Json] = doc.get("images", [])
    old_samplers: list[Json] = doc.get("samplers", [])

    used_image_indices: set[int] = set()
    used_sampler_indices: set[int] = set()
    for ti in sorted(used_tex_indices):
        if 0 <= ti < len(old_textures):
            tex = old_textures[ti]
            src_ii = gltf.texture_source(tex)
            if src_ii is not None:
                used_image_indices.add(src_ii)
            if "sampler" in tex:
                used_sampler_indices.add(int(tex["sampler"]))

    # Drop TEXCOORD_*/TANGENT attributes on primitives whose material has no textures left (unlocks detail.plain).
    if strip_unused_texcoords:
        for mesh in doc.get("meshes", []):
            for prim in mesh.get("primitives", []):
                mat_idx = prim.get("material")
                if mat_idx in textured_mat_indices:
                    continue
                attrs = prim.get("attributes", {})
                for key in list(attrs):
                    if key.startswith("TEXCOORD_") or key == "TANGENT":
                        del attrs[key]

    # Track which bufferViews are still referenced by accessors.
    old_views: list[Json] = doc.get("bufferViews", [])
    accessor_used_views: set[int] = set()
    for acc in doc.get("accessors", []):
        if "bufferView" in acc:
            accessor_used_views.add(int(acc["bufferView"]))
        sparse = acc.get("sparse")
        if isinstance(sparse, dict):
            accessor_used_views.add(int(sparse["indices"]["bufferView"]))
            accessor_used_views.add(int(sparse["values"]["bufferView"]))

    # Copy kept geometry bufferViews first.
    new_binary = bytearray()
    new_views: list[Json] = []
    view_remap: dict[int, int] = {}
    for old_vi in sorted(accessor_used_views):
        v = dict(old_views[old_vi])
        start = int(v.get("byteOffset", 0))
        length = int(v["byteLength"])
        new_binary += b"\0" * (-len(new_binary) % 4)
        v["buffer"] = 0
        v["byteOffset"] = len(new_binary)
        new_binary += old_binary[start : start + length]
        view_remap[old_vi] = len(new_views)
        new_views.append(v)

    for acc in doc.get("accessors", []):
        if "bufferView" in acc:
            acc["bufferView"] = view_remap[int(acc["bufferView"])]
        sparse = acc.get("sparse")
        if isinstance(sparse, dict):
            sparse["indices"]["bufferView"] = view_remap[int(sparse["indices"]["bufferView"])]
            sparse["values"]["bufferView"] = view_remap[int(sparse["values"]["bufferView"])]

    # Remap images, samplers, and textures.
    image_remap: dict[int, int] = {}
    new_images: list[Json] = []
    for old_ii in sorted(used_image_indices):
        img_meta = dict(old_images[old_ii])
        if old_ii in repl:
            img_bytes, mime = repl[old_ii]
        else:
            img_bytes = _image_bytes(doc, old_binary, old_ii)
            mime = str(img_meta.get("mimeType", "image/png"))
        new_binary += b"\0" * (-len(new_binary) % 4)
        new_vi = len(new_views)
        new_views.append({"buffer": 0, "byteOffset": len(new_binary), "byteLength": len(img_bytes)})
        new_binary += img_bytes
        img_meta["bufferView"] = new_vi
        img_meta["mimeType"] = mime
        img_meta.pop("uri", None)
        image_remap[old_ii] = len(new_images)
        new_images.append(img_meta)

    sampler_remap: dict[int, int] = {}
    new_samplers: list[Json] = []
    for old_si in sorted(used_sampler_indices):
        sampler_remap[old_si] = len(new_samplers)
        new_samplers.append(dict(old_samplers[old_si]))

    tex_remap: dict[int, int] = {}
    new_textures: list[Json] = []
    uses_webp = False
    for old_ti in sorted(used_tex_indices):
        tex = dict(old_textures[old_ti])
        src_ii = gltf.texture_source(tex)
        if src_ii is not None:
            new_ii = image_remap[src_ii]
            ext_raw = tex.get("extensions")
            ext = dict(ext_raw) if isinstance(ext_raw, dict) else {}
            if new_images[new_ii].get("mimeType") == "image/webp":
                tex.pop("source", None)
                ext["EXT_texture_webp"] = {"source": new_ii}
                tex["extensions"] = ext
                uses_webp = True
            else:
                ext.pop("EXT_texture_webp", None)
                if ext:
                    tex["extensions"] = ext
                else:
                    tex.pop("extensions", None)
                tex["source"] = new_ii
        if "sampler" in tex:
            tex["sampler"] = sampler_remap[int(tex["sampler"])]
        tex_remap[old_ti] = len(new_textures)
        new_textures.append(tex)

    for ext_key in ("extensionsUsed", "extensionsRequired"):
        existing_ext = list(doc.get(ext_key, []))
        if uses_webp:
            if "EXT_texture_webp" not in existing_ext:
                existing_ext.append("EXT_texture_webp")
        else:
            existing_ext = [e for e in existing_ext if e != "EXT_texture_webp"]
        if existing_ext:
            doc[ext_key] = existing_ext
        else:
            doc.pop(ext_key, None)

    for mat in materials:
        for ref in _iter_texture_refs(mat):
            ref["index"] = tex_remap[int(ref["index"])]

    if new_views:
        doc["bufferViews"] = new_views
    else:
        doc.pop("bufferViews", None)
    if new_binary:
        doc["buffers"] = [{"byteLength": len(new_binary)}]
    else:
        doc.pop("buffers", None)

    for key, values in (("images", new_images), ("textures", new_textures), ("samplers", new_samplers)):
        if values:
            doc[key] = values
        else:
            doc.pop(key, None)

    return doc, bytes(new_binary)


def _merge_factors(old: list[float], sampled: list[float]) -> list[float]:
    return [round(max(0.0, min(1.0, o * s)), 4) for o, s in zip(old, sampled, strict=True)]


def _pass1(
    doc: Json,
    binary: bytes,
    *,
    material_hints: Mapping[str, str] | None = None,
    material_labels: Mapping[str, str] | None = None,
    variance_threshold: float = 12.0,
    flat_normal_threshold: float = 8.0,
) -> tuple[Json, bytes, list[str]]:
    stripped: list[str] = []
    images = doc.get("images", [])
    decoded_cache: dict[int, Image.Image] = {}
    alb_cache: dict[int, tuple[list[float], float]] = {}
    orm_cache: dict[int, tuple[float, float, float]] = {}
    nor_cache: dict[int, bool] = {}
    occ_cache: dict[int, float] = {}

    def load_img(idx: int) -> Image.Image:
        if idx not in decoded_cache:
            decoded_cache[idx] = _decode_image(_image_bytes(doc, binary, idx))
        return decoded_cache[idx]

    def get_alb(idx: int) -> tuple[list[float], float]:
        if idx not in alb_cache:
            alb_cache[idx] = _albedo_stats(load_img(idx))
        return alb_cache[idx]

    def get_orm(idx: int) -> tuple[float, float, float]:
        if idx not in orm_cache:
            orm_cache[idx] = _orm_stats(load_img(idx))
        return orm_cache[idx]

    def get_nor_flat(idx: int) -> bool:
        if idx not in nor_cache:
            nor_cache[idx] = _is_flat_normal(load_img(idx), flat_normal_threshold)
        return nor_cache[idx]

    def get_occ_std(idx: int) -> float:
        if idx not in occ_cache:
            occ_cache[idx] = _occlusion_std(load_img(idx))
        return occ_cache[idx]

    for mid, mat in enumerate(doc.get("materials", [])):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        mat_name = str(mat.get("name") or f"material_{mid}")
        alb_idx = _image_index_for_tex_ref(doc, pbr.get("baseColorTexture"))
        nor_idx = _image_index_for_tex_ref(doc, mat.get("normalTexture"))
        orm_idx = _image_index_for_tex_ref(doc, pbr.get("metallicRoughnessTexture"))
        occ_idx = _image_index_for_tex_ref(doc, mat.get("occlusionTexture"))
        if alb_idx is None and nor_idx is None and orm_idx is None and occ_idx is None:
            continue

        tex_names = " ".join(
            str(images[i].get("name", "")) for i in (alb_idx, nor_idx, orm_idx, occ_idx) if i is not None
        )
        hinted = _lookup_label(mat_name, tex_names, material_hints)
        if hinted is not None:
            tag: str | None = hinted
        else:
            tag = _infer_material_tag(mat_name, tex_names, None)
            if tag is None:
                alb_low_var = True
                if alb_idx is not None:
                    _, std = get_alb(alb_idx)
                    alb_low_var = std <= variance_threshold
                nor_flat = True
                if nor_idx is not None:
                    nor_flat = get_nor_flat(nor_idx)
                orm_flat = True
                if orm_idx is not None:
                    _, _, gb_std = get_orm(orm_idx)
                    orm_flat = gb_std <= variance_threshold
                occ_flat = True
                if occ_idx is not None:
                    occ_flat = get_occ_std(occ_idx) <= variance_threshold
                if not (alb_low_var and nor_flat and orm_flat and occ_flat):
                    continue
                tag = "generic"
            tag = _lookup_label(mat_name, tex_names, material_labels) or tag

        if alb_idx is not None:
            sampled, _ = get_alb(alb_idx)
            existing = [float(x) for x in pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])]
            pbr["baseColorFactor"] = _merge_factors(existing, sampled)
            pbr.pop("baseColorTexture", None)
        if orm_idx is not None:
            rough_m, metal_m, _ = get_orm(orm_idx)
            pbr["roughnessFactor"] = round(float(pbr.get("roughnessFactor", 1.0)) * rough_m, 4)
            pbr["metallicFactor"] = round(float(pbr.get("metallicFactor", 1.0)) * metal_m, 4)
            pbr.pop("metallicRoughnessTexture", None)
        if nor_idx is not None:
            mat.pop("normalTexture", None)
        if occ_idx is not None:
            mat.pop("occlusionTexture", None)

        extras = mat.setdefault("extras", {})
        extras["strata_material"] = tag
        stripped.append(mat_name)

    if stripped:
        doc, binary = _prune_and_repack(doc, binary, strip_unused_texcoords=True)
    return doc, binary, stripped


def _has_ext_buffer_views(doc: Json) -> bool:
    """Whether any mesh or primitive extension references buffer views that `_prune_and_repack` does not remap."""

    def _mentions_view(obj: Any) -> bool:
        if isinstance(obj, dict):
            return any(k in ("bufferView", "bufferViews") or _mentions_view(v) for k, v in obj.items())
        return isinstance(obj, list) and any(_mentions_view(item) for item in obj)

    return any(
        _mentions_view(p.get("extensions"))
        for mesh in doc.get("meshes", [])
        for p in (mesh, *mesh.get("primitives", []))
    )


def _update_webp_extensions(doc: Json, textures: list[Json], images: list[Json], replaced_images: set[int]) -> None:
    for tex in textures:
        src_ii = gltf.texture_source(tex)
        core_src = tex.get("source")
        if core_src is not None and int(core_src) != src_ii and int(core_src) in replaced_images:
            ci = int(core_src)
            if 0 <= ci < len(images) and images[ci].get("mimeType") == "image/webp":
                tex.pop("source", None)
        if src_ii is None or src_ii not in replaced_images or not (0 <= src_ii < len(images)):
            continue
        ext_raw = tex.get("extensions")
        ext = dict(ext_raw) if isinstance(ext_raw, dict) else {}
        if images[src_ii].get("mimeType") == "image/webp":
            tex.pop("source", None)
            ext["EXT_texture_webp"] = {"source": src_ii}
            tex["extensions"] = ext
        else:
            ext.pop("EXT_texture_webp", None)
            if ext:
                tex["extensions"] = ext
            else:
                tex.pop("extensions", None)
            tex["source"] = src_ii
    uses_webp = any(isinstance((t.get("extensions") or {}).get("EXT_texture_webp"), dict) for t in textures)
    requires_webp = any(
        isinstance((t.get("extensions") or {}).get("EXT_texture_webp"), dict) and "source" not in t for t in textures
    )
    for ext_key, needed in (("extensionsUsed", uses_webp), ("extensionsRequired", requires_webp)):
        existing_ext = list(doc.get(ext_key, []))
        if needed:
            if "EXT_texture_webp" not in existing_ext:
                existing_ext.append("EXT_texture_webp")
        else:
            existing_ext = [e for e in existing_ext if e != "EXT_texture_webp"]
        if existing_ext:
            doc[ext_key] = existing_ext
        else:
            doc.pop(ext_key, None)


def _ext_buffer_view_ids(doc: Json) -> set[int]:
    """Collect integer indices under `bufferView` / `bufferViews` in mesh and primitive extensions."""
    found: set[int] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "bufferView" and isinstance(v, int) and not isinstance(v, bool):
                    found.add(v)
                elif k == "bufferViews" and isinstance(v, list):
                    for item in v:
                        if isinstance(item, int) and not isinstance(item, bool):
                            found.add(item)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    for mesh in doc.get("meshes", []):
        for p in (mesh, *mesh.get("primitives", [])):
            _walk(p.get("extensions"))
    return found


def _replace_images_preserving_views(
    doc: Json,
    old_binary: bytes,
    replacements: Mapping[int, tuple[bytes, str]],
) -> tuple[Json, bytes]:
    """Replace embedded image bytes while keeping every existing bufferView index intact for extension refs."""
    old_views: list[Json] = doc.get("bufferViews", [])
    images: list[Json] = doc.get("images", [])
    textures: list[Json] = doc.get("textures", [])

    view_non_replaced_refs: dict[int, int] = {}
    for ii, img in enumerate(images):
        if "bufferView" in img and ii not in replacements:
            vi = int(img["bufferView"])
            view_non_replaced_refs[vi] = view_non_replaced_refs.get(vi, 0) + 1
    for acc in doc.get("accessors", []):
        if "bufferView" in acc:
            vi = int(acc["bufferView"])
            view_non_replaced_refs[vi] = view_non_replaced_refs.get(vi, 0) + 1
        sparse = acc.get("sparse")
        if isinstance(sparse, dict):
            for part in ("indices", "values"):
                sub = sparse.get(part)
                if isinstance(sub, dict) and "bufferView" in sub:
                    vi = int(sub["bufferView"])
                    view_non_replaced_refs[vi] = view_non_replaced_refs.get(vi, 0) + 1
    for vi in _ext_buffer_view_ids(doc):
        view_non_replaced_refs[vi] = view_non_replaced_refs.get(vi, 0) + 1

    view_bytes_override: dict[int, bytes] = {}
    appended_images: list[tuple[int, bytes]] = []
    for ii, (img_bytes, mime) in replacements.items():
        img_meta = images[ii]
        img_meta["mimeType"] = mime
        img_meta.pop("uri", None)
        old_vi = img_meta.get("bufferView")
        if (
            old_vi is not None
            and view_non_replaced_refs.get(int(old_vi), 0) == 0
            and int(old_vi) not in view_bytes_override
        ):
            view_bytes_override[int(old_vi)] = img_bytes
        else:
            appended_images.append((ii, img_bytes))

    new_binary = bytearray()
    new_views: list[Json] = []
    for vi, orig_view in enumerate(old_views):
        v = dict(orig_view)
        if vi in view_bytes_override:
            payload = view_bytes_override[vi]
        else:
            start = int(orig_view.get("byteOffset", 0))
            payload = old_binary[start : start + int(orig_view["byteLength"])]
        new_binary += b"\0" * (-len(new_binary) % 4)
        v["buffer"] = 0
        v["byteOffset"] = len(new_binary)
        v["byteLength"] = len(payload)
        new_binary += payload
        new_views.append(v)

    for ii, img_bytes in appended_images:
        new_binary += b"\0" * (-len(new_binary) % 4)
        new_vi = len(new_views)
        new_views.append({"buffer": 0, "byteOffset": len(new_binary), "byteLength": len(img_bytes)})
        new_binary += img_bytes
        images[ii]["bufferView"] = new_vi

    _update_webp_extensions(doc, textures, images, set(replacements))
    if new_views:
        doc["bufferViews"] = new_views
    if new_binary:
        doc["buffers"] = [{"byteLength": len(new_binary)}]
    return doc, bytes(new_binary)


def _pass2_at_cap(
    doc: Json,
    binary: bytes,
    *,
    spans: Mapping[int, float],
    default_cap: int,
    max_texture_size: int,
    budget_cap: int,
    prune_unused: bool = False,
    texture_format: TextureFormat = "webp",
    jpeg_quality: int = 85,
    webp_quality: int = 82,
    orm_variance_threshold: float = 12.0,
    convert: bool = False,
) -> tuple[Json, bytes, list[str], list[str], int]:
    images = doc.get("images", [])
    resized: list[str] = []
    collapsed_orm: list[str] = []
    replacements: dict[int, tuple[bytes, str]] = {}

    normal_images: set[int] = set()
    orm_images: set[int] = set()
    for mid, mat in enumerate(doc.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        n_idx = _image_index_for_tex_ref(doc, mat.get("normalTexture"))
        if n_idx is not None:
            normal_images.add(n_idx)
        o_idx = _image_index_for_tex_ref(doc, pbr.get("metallicRoughnessTexture"))
        if o_idx is not None:
            img = _decode_image(_image_bytes(doc, binary, o_idx))
            rough_m, metal_m, gb_std = _orm_stats(img)
            if gb_std <= orm_variance_threshold:
                pbr["roughnessFactor"] = round(float(pbr.get("roughnessFactor", 1.0)) * rough_m, 4)
                pbr["metallicFactor"] = round(float(pbr.get("metallicFactor", 1.0)) * metal_m, 4)
                pbr.pop("metallicRoughnessTexture", None)
                mat_name = str(mat.get("name") or f"material_{mid}")
                collapsed_orm.append(mat_name)
            else:
                orm_images.add(o_idx)

    still_used: set[int] = set()
    for mat in doc.get("materials", []):
        for ref in _iter_texture_refs(mat):
            idx = _image_index_for_tex_ref(doc, ref)
            if idx is not None:
                still_used.add(idx)

    max_output_dim = 0
    for idx in sorted(still_used):
        raw = _image_bytes(doc, binary, idx)
        img = _decode_image(raw)
        flat = img.getcolors(FEW_COLOURS) is not None  # before resizing, which blends new ones
        w, h = img.size
        if idx in spans and w > 0 and h > 0:
            effective_span = spans[idx] * math.sqrt(max(w, h) / min(w, h))
            img_cap = min(texture_tier_for_size(effective_span, max_texture_size), budget_cap)
        else:
            img_cap = min(default_cap, budget_cap)
        img_name = str(images[idx].get("name") or f"image_{idx}")
        needs_resize = max(w, h) > img_cap
        if needs_resize:
            scale = img_cap / float(max(w, h))
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        max_output_dim = max(max_output_dim, img.size[0], img.size[1])
        is_normal = idx in normal_images
        is_orm = idx in orm_images
        is_flat = texture_format == "webp" and flat
        is_lossless = is_normal or is_flat or is_orm or (texture_format == "jpeg" and _has_alpha(img))
        wanted = "image/webp" if texture_format == "webp" else "image/png"
        if texture_format == "jpeg" and not is_lossless:
            wanted = "image/jpeg"
        already = _mime(raw) == wanted
        if convert and already and not needs_resize:
            continue  # encoding it again would only lose more of it
        encoded, mime = _encode_image(
            img,
            texture_format=texture_format,
            is_lossless=is_lossless,
            jpeg_quality=jpeg_quality,
            webp_quality=webp_quality,
        )
        if needs_resize or convert or len(encoded) < len(raw):
            replacements[idx] = (encoded, mime)
            if needs_resize:
                resized.append(f"{img_name}:{w}x{h}->{img.size[0]}x{img.size[1]}")

    has_ext_views = _has_ext_buffer_views(doc)
    has_unused = False
    if prune_unused and not has_ext_views:
        textures: list[Json] = doc.get("textures", [])
        all_referenced: set[int] = set()
        for mat in doc.get("materials", []):
            for ref in _iter_texture_refs(mat):
                tex_idx = int(ref["index"])
                if not (0 <= tex_idx < len(textures)):
                    continue
                tex = textures[tex_idx]
                if tex.get("source") is not None:
                    all_referenced.add(int(tex["source"]))
                ext = tex.get("extensions")
                webp = ext.get("EXT_texture_webp") if isinstance(ext, dict) else None
                if isinstance(webp, dict) and webp.get("source") is not None:
                    all_referenced.add(int(webp["source"]))
        has_unused = any(i not in all_referenced for i in range(len(images)))
    if has_ext_views:
        if replacements:
            doc, binary = _replace_images_preserving_views(doc, binary, replacements)
    elif replacements or collapsed_orm or has_unused:
        doc, binary = _prune_and_repack(doc, binary, replacement_images=replacements, strip_unused_texcoords=False)
    return doc, binary, resized, collapsed_orm, max_output_dim


def _pass2(
    doc: Json,
    binary: bytes,
    *,
    max_texture_size: int = 512,
    min_texture_size: int = 128,
    physical_size_m: float | None = None,
    max_texture_bytes: int | None = None,
    texture_format: TextureFormat = "webp",
    jpeg_quality: int = 85,
    webp_quality: int = 82,
    orm_variance_threshold: float = 12.0,
    convert: bool = False,
) -> tuple[Json, bytes, list[str], list[str]]:
    if min_texture_size < 16:
        raise ValueError(f"min_texture_size must be at least 16; got {min_texture_size}.")
    if max_texture_bytes is not None and max_texture_bytes <= 0:
        raise ValueError(f"max_texture_bytes must be positive; got {max_texture_bytes}.")
    default_cap = texture_tier_for_size(physical_size_m, max_texture_size)
    spans = image_world_spans(doc, binary, physical_size_m=physical_size_m) if physical_size_m is not None else {}
    budget_cap = max_texture_size
    floor = min(min_texture_size, max_texture_size)
    while True:
        # Retry from the untouched pre-Pass-2 source so halving never lossy-encodes textures twice.
        attempt_doc = copy.deepcopy(doc) if max_texture_bytes is not None and budget_cap > floor else doc
        out_doc, out_binary, resized, collapsed_orm, max_output_dim = _pass2_at_cap(
            attempt_doc,
            binary,
            spans=spans,
            default_cap=default_cap,
            max_texture_size=max_texture_size,
            budget_cap=budget_cap,
            prune_unused=max_texture_bytes is not None,
            texture_format=texture_format,
            jpeg_quality=jpeg_quality,
            webp_quality=webp_quality,
            orm_variance_threshold=orm_variance_threshold,
            convert=convert,
        )
        if (
            max_texture_bytes is None
            or budget_cap <= floor
            or max_output_dim <= floor
            or _total_image_bytes(out_doc) <= max_texture_bytes
        ):
            return out_doc, out_binary, resized, collapsed_orm
        next_cap = budget_cap // 2
        while next_cap > floor and next_cap >= max_output_dim:
            next_cap //= 2
        budget_cap = max(floor, next_cap)


def generalize_materials(
    glb_bytes: bytes,
    *,
    material_hints: Mapping[str, str] | None = None,
    material_labels: Mapping[str, str] | None = None,
    variance_threshold: float = 12.0,
    flat_normal_threshold: float = 8.0,
) -> NormalizationResult:
    """Pass 1: replace generic/tiling/near-uniform materials with scalar PBR factors and Strata material tags.

    `material_hints` unconditionally strips matched materials; `material_labels` only tags materials that are
    already stripped by `*_tile_*` naming or low pixel variance."""
    doc, binary = gltf.split_glb(glb_bytes)
    doc, binary, stripped = _pass1(
        doc,
        binary,
        material_hints=material_hints,
        material_labels=material_labels,
        variance_threshold=variance_threshold,
        flat_normal_threshold=flat_normal_threshold,
    )
    out = gltf.join_glb(doc, binary)
    report = NormalizationReport(
        bytes_before=len(glb_bytes),
        bytes_after=len(out),
        stripped_materials=stripped,
        now_plain=_is_plain_doc(doc),
    )
    return NormalizationResult(glb=out, report=report)


def compress_textures(
    glb_bytes: bytes,
    *,
    max_texture_size: int = 512,
    min_texture_size: int = 128,
    physical_size_m: float | None = None,
    max_texture_bytes: int | None = None,
    texture_format: TextureFormat = "webp",
    jpeg_quality: int = 85,
    webp_quality: int = 82,
    orm_variance_threshold: float = 12.0,
    convert: bool = False,
) -> NormalizationResult:
    """Pass 2: downsample and compress retained bespoke textures into `512 / 1024 / 2048` tiers.

    When `physical_size_m` is given, each image is sized by its unwrapped world-space display span
    (`image_world_spans`, scaled by `sqrt(max(w, h) / min(w, h))` for non-square textures), falling back to
    `physical_size_m` if UVs are missing or degenerate; when `physical_size_m` is `None`, every image uses
    `max_texture_size`. The default `max_texture_size=512` clamps those tiers to `512` unless a higher cap
    (e.g. `2048`) is passed. `max_texture_bytes` caps aggregate embedded image bytes by halving the budget
    cap (down to `min_texture_size`, default `128`) from the untouched source GLB so textures are never
    lossy-encoded twice.
    `convert` leaves every texture in `texture_format`, also one that grows by it, for a reader that opens no other (with
    `jpeg`, see-through pictures and normal and roughness maps are PNG); one already in it and small enough is kept byte for byte, so doing it twice changes nothing. A negative
    `orm_variance_threshold` keeps every metallic and roughness map."""
    doc, binary = gltf.split_glb(glb_bytes)
    doc, binary, resized, collapsed_orm = _pass2(
        doc,
        binary,
        max_texture_size=max_texture_size,
        min_texture_size=min_texture_size,
        physical_size_m=physical_size_m,
        max_texture_bytes=max_texture_bytes,
        texture_format=texture_format,
        jpeg_quality=jpeg_quality,
        webp_quality=webp_quality,
        orm_variance_threshold=orm_variance_threshold,
        convert=convert,
    )
    out = gltf.join_glb(doc, binary)
    report = NormalizationReport(
        bytes_before=len(glb_bytes),
        bytes_after=len(out),
        resized_textures=resized,
        collapsed_orm=collapsed_orm,
        now_plain=_is_plain_doc(doc),
    )
    return NormalizationResult(glb=out, report=report)


def normalize_glb(
    glb_bytes: bytes,
    *,
    generalize: bool = True,
    max_texture_size: int = 512,
    min_texture_size: int = 128,
    physical_size_m: float | None = None,
    max_texture_bytes: int | None = None,
    material_hints: Mapping[str, str] | None = None,
    material_labels: Mapping[str, str] | None = None,
    texture_format: TextureFormat = "webp",
    jpeg_quality: int = 85,
    webp_quality: int = 82,
    variance_threshold: float = 12.0,
    flat_normal_threshold: float = 8.0,
) -> NormalizationResult:
    """Run Pass 1 (optional material generalization) followed by Pass 2 (bespoke texture compression)."""
    doc, binary = gltf.split_glb(glb_bytes)
    stripped: list[str] = []
    if generalize:
        doc, binary, stripped = _pass1(
            doc,
            binary,
            material_hints=material_hints,
            material_labels=material_labels,
            variance_threshold=variance_threshold,
            flat_normal_threshold=flat_normal_threshold,
        )
    doc, binary, resized, collapsed_orm = _pass2(
        doc,
        binary,
        max_texture_size=max_texture_size,
        min_texture_size=min_texture_size,
        physical_size_m=physical_size_m,
        max_texture_bytes=max_texture_bytes,
        texture_format=texture_format,
        jpeg_quality=jpeg_quality,
        webp_quality=webp_quality,
        orm_variance_threshold=variance_threshold,
    )
    out = gltf.join_glb(doc, binary)
    report = NormalizationReport(
        bytes_before=len(glb_bytes),
        bytes_after=len(out),
        stripped_materials=stripped,
        resized_textures=resized,
        collapsed_orm=collapsed_orm,
        now_plain=_is_plain_doc(doc),
    )
    return NormalizationResult(glb=out, report=report)
