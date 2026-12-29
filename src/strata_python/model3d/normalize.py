"""Two-pass GLB asset normalization: generalize part materials first, then compress bespoke textures.

Pass 1 (`generalize_materials`) detects generic, tiling, or near-uniform materials via explicit
`material_hints` (e.g. `SemanticsLabelsAPI:material`), `*_tile_*` naming cues, or low pixel variance
(uniform RGBA albedo std, flat normals near `(128, 128, 255)`, uniform ORM, and uniform occlusion).
It replaces their textures with baked mean linear `baseColorFactor`, `metallicFactor`, and
`roughnessFactor` scalars, records `extras.strata_material`, prunes unreferenced images/textures/samplers
(preserving extension texture references) and unused `TEXCOORD_*`/`TANGENT` attributes, and leaves the
immutable master file untouched. When every material is generalized on a non-skinned mesh, the output
satisfies `detail.plain(doc) == True` without importing `manifold3d` at module load time.

Pass 2 (`compress_textures`) downsamples remaining bespoke textures into `128 / 256 / 512 / 1024` tiers
based on `physical_size_m` (clamped by `max_texture_size`), encodes opaque albedo as JPEG, keeps alpha
albedo (any alpha < 255) and non-flat normal maps as PNG, and collapses low-variance ORM
(`metallicRoughnessTexture`) maps to scalar metallic/roughness factors."""

# numpy and Pillow expose partial typing; array operations are annotated cleanly.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.model3d import gltf

Json = dict[str, Any]
_FLAT_NORMAL = np.array([128.0, 128.0, 255.0], dtype=np.float32)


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


def _is_plain_doc(doc: Json) -> bool:
    """Pure-dict equivalent of `detail.plain(doc)` so `strata-python[usd]` needs no `manifold3d`."""
    if doc.get("images") or doc.get("skins"):
        return False
    return all(
        p.get("mode", 4) == 4
        and "indices" in p
        and "targets" not in p
        and set(p["attributes"]) <= {"POSITION", "NORMAL", "COLOR_0"}
        for mesh in doc.get("meshes", [])
        for p in mesh["primitives"]
    )


def texture_tier_for_size(physical_size_m: float | None, max_texture_size: int = 512) -> int:
    """Pick a `128 / 256 / 512 / 1024` texture cap from physical size, clamped by `max_texture_size`."""
    if max_texture_size < 16:
        raise ValueError(f"max_texture_size must be at least 16; got {max_texture_size}.")
    if physical_size_m is None:
        return max_texture_size
    if physical_size_m <= 0.25:
        tier = 128
    elif physical_size_m <= 1.0:
        tier = 256
    elif physical_size_m <= 4.0:
        tier = 512
    else:
        tier = 1024
    return min(tier, max_texture_size)


def _image_bytes(doc: Json, binary: bytes, image_idx: int) -> bytes:
    img = doc["images"][image_idx]
    view = doc["bufferViews"][img["bufferView"]]
    start = view.get("byteOffset", 0)
    end = start + view["byteLength"]
    return binary[start:end]


def _decode_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as loaded:
        return loaded.convert("RGBA" if "A" in loaded.getbands() else "RGB").copy()


def _image_index_for_tex_ref(doc: Json, tex_ref: Json | None) -> int | None:
    if not isinstance(tex_ref, dict) or "index" not in tex_ref:
        return None
    tex_idx = int(tex_ref["index"])
    textures = doc.get("textures", [])
    if not (0 <= tex_idx < len(textures)):
        return None
    src = textures[tex_idx].get("source")
    return int(src) if src is not None else None


def _is_flat_normal(img: Image.Image, threshold: float) -> bool:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    diff = np.abs(arr - _FLAT_NORMAL).mean(axis=(0, 1))
    return float(diff.max()) <= threshold


def _srgb_array_to_linear(rgb: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _albedo_stats(img: Image.Image) -> tuple[list[float], float]:
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb_linear = _srgb_array_to_linear(rgba[..., :3])
    rgb_mean = rgb_linear.mean(axis=(0, 1))
    alpha_mean = float(rgba[..., 3].mean())
    rgba_std = float((rgba * 255.0).std(axis=(0, 1)).max())
    linear = [round(float(c), 4) for c in rgb_mean]
    return [*linear, round(alpha_mean, 4)], rgba_std


def _orm_stats(img: Image.Image) -> tuple[float, float, float]:
    """Return `(mean_roughness, mean_metallic, max_gb_std_255)` from glTF ORM (R=occ, G=rough, B=metal)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    rough_mean = float(rgb[..., 1].mean() / 255.0)
    metal_mean = float(rgb[..., 2].mean() / 255.0)
    gb_std = float(rgb[..., 1:3].std(axis=(0, 1)).max())
    return round(rough_mean, 4), round(metal_mean, 4), gb_std


def _occlusion_std(img: Image.Image) -> float:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    return float(rgb[..., 0].std())


def _infer_material_tag(mat_name: str, tex_name: str, hints: Mapping[str, str] | None) -> str | None:
    if hints:
        for key in (mat_name, tex_name):
            if key and key in hints:
                return hints[key]
        low_mat = mat_name.lower()
        for hint_key, tag in hints.items():
            if hint_key.lower() == low_mat:
                return tag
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


def _encode_image(img: Image.Image, *, as_jpeg: bool, jpeg_quality: int) -> tuple[bytes, str]:
    buf = io.BytesIO()
    if as_jpeg:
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
            if "source" in tex:
                used_image_indices.add(int(tex["source"]))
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
    for old_ti in sorted(used_tex_indices):
        tex = dict(old_textures[old_ti])
        if "source" in tex:
            tex["source"] = image_remap[int(tex["source"])]
        if "sampler" in tex:
            tex["sampler"] = sampler_remap[int(tex["sampler"])]
        tex_remap[old_ti] = len(new_textures)
        new_textures.append(tex)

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
    variance_threshold: float = 12.0,
    flat_normal_threshold: float = 8.0,
) -> tuple[Json, bytes, list[str]]:
    stripped: list[str] = []
    images = doc.get("images", [])
    decoded_cache: dict[int, Image.Image] = {}

    def load_img(idx: int) -> Image.Image:
        if idx not in decoded_cache:
            decoded_cache[idx] = _decode_image(_image_bytes(doc, binary, idx))
        return decoded_cache[idx]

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
        tag = _infer_material_tag(mat_name, tex_names, material_hints)
        if tag is None:
            alb_low_var = True
            if alb_idx is not None:
                _, std = _albedo_stats(load_img(alb_idx))
                alb_low_var = std <= variance_threshold
            nor_flat = True
            if nor_idx is not None:
                nor_flat = _is_flat_normal(load_img(nor_idx), flat_normal_threshold)
            orm_flat = True
            if orm_idx is not None:
                _, _, gb_std = _orm_stats(load_img(orm_idx))
                orm_flat = gb_std <= variance_threshold
            occ_flat = True
            if occ_idx is not None:
                occ_flat = _occlusion_std(load_img(occ_idx)) <= variance_threshold
            if not (alb_low_var and nor_flat and orm_flat and occ_flat):
                continue
            tag = "generic"

        if alb_idx is not None:
            sampled, _ = _albedo_stats(load_img(alb_idx))
            existing = [float(x) for x in pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])]
            pbr["baseColorFactor"] = _merge_factors(existing, sampled)
            pbr.pop("baseColorTexture", None)
        if orm_idx is not None:
            rough_m, metal_m, _ = _orm_stats(load_img(orm_idx))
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


def _pass2(
    doc: Json,
    binary: bytes,
    *,
    max_texture_size: int = 512,
    physical_size_m: float | None = None,
    jpeg_quality: int = 85,
    orm_variance_threshold: float = 12.0,
) -> tuple[Json, bytes, list[str], list[str]]:
    cap = texture_tier_for_size(physical_size_m, max_texture_size)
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

    for idx in sorted(still_used):
        raw = _image_bytes(doc, binary, idx)
        img = _decode_image(raw)
        w, h = img.size
        img_name = str(images[idx].get("name") or f"image_{idx}")
        needs_resize = max(w, h) > cap
        if needs_resize:
            scale = cap / float(max(w, h))
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        is_normal = idx in normal_images
        is_orm = idx in orm_images
        as_jpeg = (not is_normal) and (not is_orm) and (not _has_alpha(img))
        encoded, mime = _encode_image(img, as_jpeg=as_jpeg, jpeg_quality=jpeg_quality)
        if needs_resize or len(encoded) < len(raw):
            replacements[idx] = (encoded, mime)
            if needs_resize:
                resized.append(f"{img_name}:{w}x{h}->{img.size[0]}x{img.size[1]}")

    if replacements or collapsed_orm:
        doc, binary = _prune_and_repack(doc, binary, replacement_images=replacements, strip_unused_texcoords=False)
    return doc, binary, resized, collapsed_orm


def generalize_materials(
    glb_bytes: bytes,
    *,
    material_hints: Mapping[str, str] | None = None,
    variance_threshold: float = 12.0,
    flat_normal_threshold: float = 8.0,
) -> NormalizationResult:
    """Pass 1: replace generic/tiling/near-uniform materials with scalar PBR factors and Strata material tags."""
    doc, binary = gltf.split_glb(glb_bytes)
    doc, binary, stripped = _pass1(
        doc,
        binary,
        material_hints=material_hints,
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
    physical_size_m: float | None = None,
    jpeg_quality: int = 85,
    orm_variance_threshold: float = 12.0,
) -> NormalizationResult:
    """Pass 2: downsample and compress retained bespoke textures into `128 / 256 / 512 / 1024` tiers."""
    doc, binary = gltf.split_glb(glb_bytes)
    doc, binary, resized, collapsed_orm = _pass2(
        doc,
        binary,
        max_texture_size=max_texture_size,
        physical_size_m=physical_size_m,
        jpeg_quality=jpeg_quality,
        orm_variance_threshold=orm_variance_threshold,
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
    physical_size_m: float | None = None,
    material_hints: Mapping[str, str] | None = None,
    jpeg_quality: int = 85,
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
            variance_threshold=variance_threshold,
            flat_normal_threshold=flat_normal_threshold,
        )
    doc, binary, resized, collapsed_orm = _pass2(
        doc,
        binary,
        max_texture_size=max_texture_size,
        physical_size_m=physical_size_m,
        jpeg_quality=jpeg_quality,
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
