"""Faults in a self-contained GLB that a person would otherwise only find by looking.

Wasted and too-coarse triangles stay in `model3d.waste`; this module provides fast deterministic checks
(geometry validity, winding, whole-model clips, triangle bloat, pinched sheets, stray debris, placement,
draw-call count, textures/UVs, and KHR_physics_rigid_bodies sanity) plus derived-LOD, multi-angle render,
and WebGPU `looks/light` checks."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

import io
import math
from typing import Any, Literal, TypeGuard, cast

import numpy as np
from PIL import Image

from strata_python.contracts import ApiModel
from strata_python.model3d import detail, gltf, normalize, still, waste

Severity = Literal["fail", "warn"]

INSIDE_OUT = 0.01  # of a model's one-sided faces: below this, stray slivers
SPARE = 0.25  # of its triangles that could go with nothing to see
STRAY = 0.02  # of its triangles with no area, or drawn twice
HEAVY_WARN = 100_000
HEAVY_FAIL = 200_000
MICRO_TRIS = 10_000
MICRO_AREA_SHARE = 0.01
COPLANAR_MIN = 50
COPLANAR_SHARE = 0.05
MEDIUM_AREA_KEPT = 0.85
MEDIUM_SIDE_MIN_SHARE = 0.05
MEDIUM_SIDE_KEPT = 0.75
DEGENERATE_FAIL_SHARE = 0.50
MIN_EXTENT = 1e-6
STRAY_AREA_SHARE = 0.95
STRAY_DIAG_RATIO = 0.5
GROUND_TOL_REAL = 0.05
GROUND_TOL_ABS_REAL = 0.02
GROUND_TOL_GENERIC = 0.25
GROUND_TOL_ABS_GENERIC = 0.05
PIVOT_TOL = 0.5
PRIMS_WARN = 100
PRIMS_FAIL = 300
TEX_MAX_SIDE = 2048
TEX_BYTES_WARN = 10_000_000
TEX_BYTES_FAIL = 25_000_000
LOW_RES_SPAN_M = 0.5
LOW_RES_MAX_SIDE = 128
DENSITY_MIN_KG_M3 = 0.01
DENSITY_MAX_KG_M3 = 25_000.0
JOINT_OUTSIDE_FACTOR = 2.0
JOINT_OUTSIDE_MIN_M = 1.0
RENDER_SIZE = 96
RENDER_BLANK_MAX_COV = 0.01
RENDER_BLANK_MIN_COV = 0.002
RENDER_DARK_MEAN = 0.025
RENDER_DARK_STD = 0.015
RENDER_FLAT_STD = 0.005
RENDER_LOD_RGBA_DIFF = 0.12
RENDER_LOD_ALPHA_DIFF = 0.15
RENDER_VIEWS: tuple[tuple[str, float, float], ...] = (
    ("front", still.YAW, still.PITCH),
    ("back", (still.YAW + 180.0) % 360.0, still.PITCH),
    ("side", (still.YAW - 90.0) % 360.0, still.PITCH),
)

_DIRECTIONS = (
    (0, "+X", "-X"),
    (1, "+Y", "-Y"),
    (2, "+Z", "-Z"),
)


class Finding(ApiModel):
    check: str
    severity: Severity
    message: str


def _is_number(value: Any) -> TypeGuard[int | float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _active_node_indices(doc: dict[str, Any]) -> set[int]:
    """Node indices reachable from the active scene (or parentless roots when no scene exists)."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    scenes: list[dict[str, Any]] = doc.get("scenes", [])
    if scenes:
        scene_idx = doc.get("scene", 0)
        roots: list[int] = (
            list(scenes[scene_idx].get("nodes", [])) if _is_int(scene_idx) and 0 <= scene_idx < len(scenes) else []
        )
    else:
        children = {c for n in nodes for c in n.get("children", []) if _is_int(c)}
        roots = [i for i in range(len(nodes)) if i not in children]
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        idx = stack.pop()
        if not _is_int(idx) or not (0 <= idx < len(nodes)) or idx in seen:
            continue
        seen.add(idx)
        for child in nodes[idx].get("children", []):
            if _is_int(child):
                stack.append(child)
    return seen


def _active_mesh_indices(doc: dict[str, Any]) -> set[int]:
    """Mesh indices referenced by nodes reachable in the active scene."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    return {mesh_idx for idx in _active_node_indices(doc) if _is_int(mesh_idx := nodes[idx].get("mesh"))}


def _parse_model(doc: dict[str, Any], binary: bytes, model: gltf.Glb | None) -> gltf.Glb | None:
    if model is not None:
        return model
    try:
        return gltf.Glb.from_parts(doc, binary)
    except gltf.ModelError:
        return None


def _surface_stats(
    doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None
) -> tuple[int, float, dict[str, float], list[tuple[int, float]]]:
    """Return `(total_tris, total_area, cardinal_area_by_dir, per_surface_tris_area)` in world space."""
    parsed = _parse_model(doc, binary, model)
    if parsed is None:
        return 0, 0.0, {}, []
    total_tris = 0
    total_area = 0.0
    dirs: dict[str, float] = {name: 0.0 for _, pos_name, neg_name in _DIRECTIONS for name in (pos_name, neg_name)}
    per_surface: list[tuple[int, float]] = []
    for s in parsed.surfaces:
        if len(s.faces) == 0:
            continue
        corners = s.points[s.faces].astype(np.float64)
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        norms = np.linalg.norm(cross, axis=1)
        areas = norms * 0.5
        s_tris = len(s.faces)
        s_area = float(areas.sum())
        total_tris += s_tris
        total_area += s_area
        per_surface.append((s_tris, s_area))
        nz = norms > 0.0
        if nz.any():
            unit = cross[nz] / norms[nz, None]
            nz_areas = areas[nz]
            for axis, pos_name, neg_name in _DIRECTIONS:
                dirs[pos_name] += float(nz_areas[unit[:, axis] > 0.7].sum())
                dirs[neg_name] += float(nz_areas[unit[:, axis] < -0.7].sum())
    return total_tris, total_area, dirs, per_surface


def geometry(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Non-finite coordinates/normals, mostly zero-area triangles, or a collapsed bounding box."""
    if model is None:
        try:
            model = gltf.Glb.from_parts(doc, binary)
        except gltf.ModelError as e:
            return [Finding(check="unreadable geometry", severity="fail", message=str(e))]
    out: list[Finding] = []
    bad_normals = False
    bad_points = False
    empty_tris = 0
    tot_tris = 0
    for s in model.surfaces:
        if not np.isfinite(s.points).all():
            bad_points = True
        if s.normals is not None and not np.isfinite(s.normals).all():
            bad_normals = True
        if len(s.faces):
            corners = s.points[s.faces].astype(np.float64)
            areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
            tot_tris += len(s.faces)
            empty_tris += int((areas <= 1e-12).sum())
    if bad_points or bad_normals:
        what = (
            "positions"
            if bad_points and not bad_normals
            else "normals"
            if bad_normals and not bad_points
            else "positions and normals"
        )
        out.append(
            Finding(
                check="non-finite geometry",
                severity="fail",
                message=f"Model contains NaN or infinite vertex {what}.",
            )
        )
    low, high = model.bounds
    diag = math.dist(low, high)
    if not math.isfinite(diag) or diag <= MIN_EXTENT:
        out.append(
            Finding(
                check="degenerate geometry",
                severity="fail",
                message=f"Model bounding box has near-zero size ({diag:.3g} m diagonal).",
            )
        )
    elif tot_tris > 0 and empty_tris / tot_tris >= DEGENERATE_FAIL_SHARE:
        out.append(
            Finding(
                check="degenerate geometry",
                severity="fail",
                message=f"{empty_tris:,} of {tot_tris:,} triangles have zero area.",
            )
        )
    return out


def inside_out(doc: dict[str, Any], binary: bytes) -> list[Finding]:
    """A face is drawn from the side its corners run anticlockwise, and lit by its normals: where the two disagree, a
    viewer drops the near side and shows the inside of the far one. Two-sided materials are drawn either way."""
    wrong = total = 0
    meshes: list[dict[str, Any]] = doc.get("meshes", [])
    accessors: list[dict[str, Any]] = doc.get("accessors", [])
    materials: list[dict[str, Any]] = doc.get("materials", [])
    for mesh_idx in sorted(_active_mesh_indices(doc)):
        if not (0 <= mesh_idx < len(meshes)):
            continue
        for p in meshes[mesh_idx].get("primitives", []):
            mat_idx = p.get("material")
            material = materials[mat_idx] if _is_int(mat_idx) and 0 <= mat_idx < len(materials) else {}
            attrs = p.get("attributes", {})
            # Only a list of triangles (mode 4, the default) reads three corners at a time.
            if p.get("mode", 4) != 4 or material.get("doubleSided") or "POSITION" not in attrs or "NORMAL" not in attrs:
                continue
            acc_ids: list[Any] = [attrs["POSITION"], attrs["NORMAL"]]
            if "indices" in p:
                acc_ids.append(p["indices"])
            if any(
                not _is_int(ai)
                or not (0 <= ai < len(accessors))
                or "sparse" in accessors[ai]
                or "bufferView" not in accessors[ai]
                for ai in acc_ids
            ):
                continue
            points = detail._read(doc, binary, attrs["POSITION"]).astype(np.float64)
            normals = detail._read(doc, binary, attrs["NORMAL"]).astype(np.float64)
            if len(normals) != len(points):
                return [
                    Finding(
                        check="unreadable geometry",
                        severity="fail",
                        message="Normal count does not match vertex position count.",
                    )
                ]
            if "indices" in p:
                raw_idx = detail._read(doc, binary, p["indices"]).reshape(-1)
                if len(raw_idx) % 3 != 0:
                    return [
                        Finding(
                            check="unreadable geometry",
                            severity="fail",
                            message=f"Triangle index count ({len(raw_idx)}) is not a multiple of 3.",
                        )
                    ]
                faces = raw_idx.reshape(-1, 3).astype(np.int64)
            else:
                usable = (len(points) // 3) * 3
                faces = np.arange(usable, dtype=np.int64).reshape(-1, 3)
            if len(faces) == 0:
                continue
            if (faces < 0).any() or (faces >= len(points)).any():
                return [
                    Finding(
                        check="unreadable geometry",
                        severity="fail",
                        message="Triangle index references an out-of-range vertex.",
                    )
                ]
            a, b, c = (points[faces[:, i]] for i in range(3))
            facing = np.einsum("ij,ij->i", np.cross(b - a, c - a), normals[faces].sum(axis=1))
            wrong += int((facing < 0).sum())
            total += len(faces)
    if not total or wrong / total <= INSIDE_OUT:
        return []
    return [
        Finding(
            check="inside out",
            severity="fail",
            message=f"{wrong:,} of {total:,} one-sided faces point inwards, so parts show their insides.",
        )
    ]


def bloat(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Extreme triangle counts, or a single part spending >= 10k triangles on under 1% of the model's surface."""
    total_tris, total_area, _, per_surface = _surface_stats(doc, binary, model=model)
    if total_tris == 0:
        return []
    out: list[Finding] = []
    if total_tris > HEAVY_FAIL:
        out.append(
            Finding(
                check="too many triangles",
                severity="fail",
                message=f"Model has {total_tris:,} triangles (limit {HEAVY_FAIL:,}).",
            )
        )
    elif total_tris > HEAVY_WARN:
        out.append(
            Finding(
                check="many triangles",
                severity="warn",
                message=f"Model has {total_tris:,} triangles (heavy above {HEAVY_WARN:,}).",
            )
        )
    if total_area > 0.0:
        worst: tuple[int, float] | None = None
        for tris, area in per_surface:
            share = area / total_area
            if tris >= MICRO_TRIS and share < MICRO_AREA_SHARE and (worst is None or tris > worst[0]):
                worst = (tris, share)
        if worst is not None:
            out.append(
                Finding(
                    check="micro-detail bloat",
                    severity="fail",
                    message=f"One part spends {worst[0]:,} triangles on {worst[1] * 100:.2f}% of the model's surface.",
                )
            )
    return out


def coplanar_sheets(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Opposite-wound faces sharing the same three rounded positions, which can pinch or tear when simplified."""
    parsed = _parse_model(doc, binary, model)
    if parsed is None:
        return []
    opposing = total = 0
    for s in parsed.surfaces:
        if len(s.faces) == 0:
            continue
        pos = s.points.astype(np.float32)
        faces = s.faces.astype(np.uint32)
        _, inv = np.unique(np.round(pos, 5), axis=0, return_inverse=True)
        wf = inv.reshape(-1)[faces].astype(np.uint32)
        keep = (wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 2] != wf[:, 0])
        wf = wf[keep]
        total += len(wf)
        if len(wf) == 0:
            continue
        # Cyclic-rotation parity distinguishes CCW vs CW winding on the same three vertices.
        a, b, c = wf[:, 0], wf[:, 1], wf[:, 2]
        is_fwd = ((a < b) & (b < c)) | ((b < c) & (c < a)) | ((c < a) & (a < b))
        sf = np.ascontiguousarray(np.sort(wf, axis=1), dtype=np.uint32)
        _, group = np.unique(sf.view(np.dtype((np.void, 12))), return_inverse=True)
        group = group.reshape(-1)
        n_groups = int(group.max()) + 1
        fwd_cnt = np.bincount(group, weights=is_fwd.astype(np.int64), minlength=n_groups).astype(np.int64)
        rev_cnt = np.bincount(group, weights=(~is_fwd).astype(np.int64), minlength=n_groups).astype(np.int64)
        opposing += int((2 * np.minimum(fwd_cnt, rev_cnt)).sum())
    if total == 0 or opposing < COPLANAR_MIN or opposing / total < COPLANAR_SHARE:
        return []
    return [
        Finding(
            check="pinched sheets",
            severity="warn",
            message=f"{opposing:,} of {total:,} triangles share vertices back-to-back and may tear when simplified.",
        )
    ]


def stray_debris(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Detect detached stray geometry inflating the bounding box beyond twice the core 95%-area extent."""
    parsed = _parse_model(doc, binary, model)
    if parsed is None:
        return []
    low, high = parsed.bounds
    diag = math.dist(low, high)
    if not math.isfinite(diag) or diag <= MIN_EXTENT:
        return []
    tri_chunks: list[np.ndarray[Any, Any]] = []
    area_chunks: list[np.ndarray[Any, Any]] = []
    for s in parsed.surfaces:
        if len(s.faces) == 0:
            continue
        corners = s.points[s.faces].astype(np.float64)
        areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        nz = areas > 0.0
        if nz.any():
            tri_chunks.append(corners[nz])
            area_chunks.append(areas[nz])
    if not tri_chunks:
        return []
    tris = np.concatenate(tri_chunks, axis=0)
    areas = np.concatenate(area_chunks, axis=0)
    if len(tris) < 2:
        return []
    cents = tris.mean(axis=1)
    tot_area = float(areas.sum())
    if tot_area <= 0.0:
        return []
    med = np.empty(3, dtype=np.float64)
    for ax in range(3):
        ord_ax = np.argsort(cents[:, ax])
        idx = int(np.searchsorted(np.cumsum(areas[ord_ax]), 0.5 * tot_area))
        med[ax] = cents[ord_ax[min(idx, len(ord_ax) - 1)], ax]
    dists = np.linalg.norm(cents - med, axis=1)
    order = np.argsort(dists)
    k = int(np.searchsorted(np.cumsum(areas[order]), STRAY_AREA_SHARE * tot_area)) + 1
    core_pts = tris[order[: min(k, len(order))]].reshape(-1, 3)
    core_diag = float(np.linalg.norm(core_pts.max(axis=0) - core_pts.min(axis=0)))
    if core_diag < STRAY_DIAG_RATIO * diag:
        return [
            Finding(
                check="stray debris",
                severity="fail",
                message=(
                    f"{STRAY_AREA_SHARE * 100:.0f}% of surface area fits inside {core_diag / diag * 100:.0f}% of the "
                    "bounding box; stray geometry is inflating bounds."
                ),
            )
        ]
    return []


def placement(
    doc: dict[str, Any], binary: bytes, *, real_size: bool = False, model: gltf.Glb | None = None
) -> list[Finding]:
    """Warn when a model floats/sinks relative to y=0 or sits horizontally far off origin."""
    parsed = _parse_model(doc, binary, model)
    if parsed is None:
        return []
    low, high = parsed.bounds
    mh = high[1] - low[1]
    mw = max(high[0] - low[0], high[2] - low[2])
    out: list[Finding] = []
    tol = (
        max(GROUND_TOL_REAL * mh, GROUND_TOL_ABS_REAL)
        if real_size
        else max(GROUND_TOL_GENERIC * mh, GROUND_TOL_ABS_GENERIC)
    )
    if mh > MIN_EXTENT and abs(low[1]) > tol:
        where = "above" if low[1] > 0 else "below"
        out.append(
            Finding(
                check="off floor",
                severity="warn",
                message=f"Lowest point sits {abs(low[1]):.3g} m {where} y=0 (height {mh:.3g} m).",
            )
        )
    horiz = math.hypot((low[0] + high[0]) / 2.0, (low[2] + high[2]) / 2.0)
    if mw > MIN_EXTENT and horiz > PIVOT_TOL * mw:
        out.append(
            Finding(
                check="off centre",
                severity="warn",
                message=f"Horizontal centre sits {horiz:.3g} m from the origin (footprint {mw:.3g} m).",
            )
        )
    return out


def draw_calls(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Flag models split across too many separate draw primitives."""
    parsed = _parse_model(doc, binary, model)
    if parsed is None:
        return []
    n = len(parsed.surfaces)
    if n > PRIMS_FAIL:
        return [
            Finding(
                check="too many parts",
                severity="fail",
                message=f"Model has {n:,} separate draw primitives (limit {PRIMS_FAIL:,}).",
            )
        ]
    if n > PRIMS_WARN:
        return [
            Finding(
                check="many parts",
                severity="warn",
                message=f"Model has {n:,} separate draw primitives (heavy above {PRIMS_WARN:,}).",
            )
        ]
    return []


def _image_view_bytes(doc: dict[str, Any], binary: bytes, image: dict[str, Any]) -> bytes | None:
    bv_idx = image.get("bufferView")
    views: list[dict[str, Any]] = doc.get("bufferViews", [])
    if not _is_int(bv_idx) or not (0 <= bv_idx < len(views)):
        return None
    bv = views[bv_idx]
    start = bv.get("byteOffset", 0)
    length = bv.get("byteLength")
    if not _is_int(start) or not _is_int(length) or start < 0 or length <= 0 or start + length > len(binary):
        return None
    return binary[start : start + length]


def textures(
    doc: dict[str, Any], binary: bytes, *, real_size: bool = False, model: gltf.Glb | None = None
) -> list[Finding]:
    """Validate texture UVs, embedded image decoding, blank albedos, payload size, orphans, and texel density."""
    mats: list[dict[str, Any]] = doc.get("materials", [])
    texs: list[dict[str, Any]] = doc.get("textures", [])
    imgs: list[dict[str, Any]] = doc.get("images", [])
    meshes: list[dict[str, Any]] = doc.get("meshes", [])
    out: list[Finding] = []

    def _effective_tex_coord(ref: dict[str, Any]) -> int:
        ext = ref.get("extensions")
        if isinstance(ext, dict):
            khr = ext.get("KHR_texture_transform")
            if isinstance(khr, dict) and _is_int(khr.get("texCoord")):
                return int(khr["texCoord"])
        tc = ref.get("texCoord", 0)
        return int(tc) if _is_int(tc) else 0

    def _texture_sources(tex: dict[str, Any]) -> set[int]:
        found: set[int] = set()
        src = tex.get("source")
        if _is_int(src):
            found.add(int(src))
        ext = tex.get("extensions")
        if isinstance(ext, dict):
            for val in ext.values():
                if isinstance(val, dict) and _is_int(val.get("source")):
                    found.add(int(val["source"]))
        return found

    missing_uv = 0
    for mesh_idx in sorted(_active_mesh_indices(doc)):
        if not (0 <= mesh_idx < len(meshes)):
            continue
        for p in meshes[mesh_idx].get("primitives", []):
            mat_idx = p.get("material")
            if not _is_int(mat_idx) or not (0 <= mat_idx < len(mats)):
                continue
            mat = mats[mat_idx]
            attrs = p.get("attributes", {})
            refs = normalize._iter_texture_refs(mat)
            if any(f"TEXCOORD_{_effective_tex_coord(ref)}" not in attrs for ref in refs):
                missing_uv += 1
    if missing_uv:
        out.append(
            Finding(
                check="missing UVs",
                severity="fail",
                message=f"{missing_uv:,} textured part(s) lack the required TEXCOORD attribute.",
            )
        )

    ref_imgs: set[int] = set()
    albedo_imgs: set[int] = set()
    broken_tex_refs = 0
    for mat in mats:
        pbr = mat.get("pbrMetallicRoughness", {})
        base_ref = pbr.get("baseColorTexture") if isinstance(pbr, dict) else None
        if isinstance(base_ref, dict):
            bti = cast(dict[str, Any], base_ref).get("index")
            if _is_int(bti) and 0 <= bti < len(texs):
                bsrc = gltf.texture_source(texs[bti])
                if bsrc is not None and 0 <= bsrc < len(imgs):
                    albedo_imgs.add(bsrc)
        for ref in normalize._iter_texture_refs(mat):
            ti = ref.get("index")
            if not _is_int(ti) or not (0 <= ti < len(texs)):
                broken_tex_refs += 1
                continue
            srcs = _texture_sources(texs[ti])
            if not srcs or any(not (0 <= s < len(imgs)) for s in srcs):
                broken_tex_refs += 1
            ref_imgs.update(s for s in srcs if 0 <= s < len(imgs))

    orphan_count = len(imgs) - len(ref_imgs)
    tot_bytes = 0
    max_side = 0
    corrupt_count = broken_tex_refs
    blank_count = 0
    img_dims: dict[int, tuple[int, int]] = {}
    for idx, im in enumerate(imgs):
        raw = _image_view_bytes(doc, binary, im)
        if raw is None:
            corrupt_count += 1
            continue
        tot_bytes += len(raw)
        try:
            with Image.open(io.BytesIO(raw)) as pil:
                pil.load()
                iw, ih = pil.size
                img_dims[idx] = (iw, ih)
                max_side = max(max_side, iw, ih)
                if idx in albedo_imgs:
                    arr = np.asarray(pil.convert("RGBA"))
                    if arr[..., 3].max() == 0 or arr[..., :3].max() == 0:
                        blank_count += 1
        except Exception:
            corrupt_count += 1

    if corrupt_count:
        out.append(
            Finding(
                check="corrupt texture",
                severity="fail",
                message=f"{corrupt_count:,} embedded texture image(s) could not be decoded.",
            )
        )
    if blank_count:
        out.append(
            Finding(
                check="blank texture",
                severity="fail",
                message=f"{blank_count:,} base-colour texture(s) are completely black or transparent.",
            )
        )
    if tot_bytes > TEX_BYTES_FAIL:
        out.append(
            Finding(
                check="oversized textures",
                severity="fail",
                message=f"Embedded textures total {tot_bytes / 1e6:.1f} MB (limit {TEX_BYTES_FAIL / 1e6:.0f} MB).",
            )
        )
    elif tot_bytes > TEX_BYTES_WARN or max_side > TEX_MAX_SIDE:
        out.append(
            Finding(
                check="oversized textures",
                severity="warn",
                message=f"Embedded textures reach {max_side:,} px ({tot_bytes / 1e6:.1f} MB).",
            )
        )
    if orphan_count > 0:
        out.append(
            Finding(
                check="unused textures",
                severity="warn",
                message=f"{orphan_count:,} embedded image(s) are not referenced by any material.",
            )
        )

    parsed = _parse_model(doc, binary, model)
    if real_size and albedo_imgs and parsed is not None:
        longest = max(parsed.size)
        if longest > MIN_EXTENT:
            try:
                spans = normalize.image_world_spans(doc, binary, physical_size_m=longest)
            except (ValueError, KeyError, IndexError, gltf.ModelError):
                spans = {}
            worst_low: tuple[float, int, int] | None = None
            for idx in albedo_imgs:
                span = spans.get(idx, 0.0)
                dims = img_dims.get(idx)
                if (
                    dims is not None
                    and span > LOW_RES_SPAN_M
                    and max(dims) <= LOW_RES_MAX_SIDE
                    and (worst_low is None or span > worst_low[0])
                ):
                    worst_low = (span, dims[0], dims[1])
            if worst_low is not None:
                span, iw, ih = worst_low
                out.append(
                    Finding(
                        check="low-res texture",
                        severity="warn",
                        message=f"A {iw}x{ih} texture is stretched across {span:.2f} m of surface.",
                    )
                )
    return out


def _point_to_aabb_distance(
    point: np.ndarray[Any, Any], low: tuple[float, float, float], high: tuple[float, float, float]
) -> float:
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    clamped = np.clip(point, lo, hi)
    return float(np.linalg.norm(point - clamped))


def physics(doc: dict[str, Any], binary: bytes, *, model: gltf.Glb | None = None) -> list[Finding]:
    """Check `KHR_physics_rigid_bodies` masses, colliders, bulk density, and joint definitions/anchors."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    ext_used = doc.get("extensionsUsed", [])
    has_ext = "KHR_physics_rigid_bodies" in ext_used or any(
        isinstance(n.get("extensions", {}).get("KHR_physics_rigid_bodies"), dict) for n in nodes
    )
    if not has_ext:
        return []

    parsed = _parse_model(doc, binary, model)
    pjoints: list[Any] = doc.get("extensions", {}).get("KHR_physics_rigid_bodies", {}).get("physicsJoints", [])
    shapes: list[dict[str, Any]] = doc.get("extensions", {}).get("KHR_implicit_shapes", {}).get("shapes", [])
    children_map: dict[int, list[int]] = {
        i: [c for c in n.get("children", []) if _is_int(c) and 0 <= c < len(nodes)] for i, n in enumerate(nodes)
    }
    parent_map: dict[int, int] = {}
    for parent_idx, kids in children_map.items():
        for kid in kids:
            parent_map.setdefault(kid, parent_idx)

    def pext_of(idx: int) -> dict[str, Any]:
        ext = nodes[idx].get("extensions", {}).get("KHR_physics_rigid_bodies")
        return ext if isinstance(ext, dict) else {}

    def subtree(root: int) -> set[int]:
        seen: set[int] = set()
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(children_map.get(cur, []))
        return seen

    def nearest_rb(idx: int) -> int | None:
        seen: set[int] = set()
        cur: int | None = idx
        while cur is not None and cur not in seen:
            seen.add(cur)
            if "motion" in pext_of(cur):
                return cur
            cur = parent_map.get(cur)
        return None

    world: dict[int, np.ndarray[Any, Any]] = {}
    if parsed is not None:
        try:
            world = parsed._world(parsed._nodes())
        except (gltf.ModelError, KeyError, IndexError, TypeError, ValueError):
            world = {}

    low, high = parsed.bounds if parsed is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    diag = math.dist(low, high) if parsed is not None else 0.0
    max_joint_dist = max(JOINT_OUTSIDE_FACTOR * diag, JOINT_OUTSIDE_MIN_M)

    broken_phys: list[str] = []
    missing_col = 0
    bad_joints = 0
    has_dyn = False
    tot_mass = 0.0
    joint_constrained: set[int] = set()

    def is_ancestor(ancestor: int, node: int) -> bool:
        seen: set[int] = set()
        cur = parent_map.get(node)
        while cur is not None and cur not in seen:
            if cur == ancestor:
                return True
            seen.add(cur)
            cur = parent_map.get(cur)
        return False

    has_static_collider = any("collider" in pext_of(k) and nearest_rb(k) is None for k in range(len(nodes)))
    for ni in range(len(nodes)):
        pext = pext_of(ni)
        if "joint" in pext:
            j = pext["joint"]
            if not isinstance(j, dict):
                bad_joints += 1
                continue
            cn = j.get("connectedNode")
            ji = j.get("joint")
            if not _is_int(cn) or not (0 <= cn < len(nodes)) or not _is_int(ji) or not (0 <= ji < len(pjoints)):
                bad_joints += 1
            else:
                rb_a = nearest_rb(ni)
                rb_b = nearest_rb(cn)
                # Exempt a child body jointed to an ancestor rigid body or to a static body with a collider.
                if rb_a is not None and rb_b is not None and rb_a != rb_b:
                    if is_ancestor(rb_b, rb_a):
                        joint_constrained.add(rb_a)
                    elif is_ancestor(rb_a, rb_b):
                        joint_constrained.add(rb_b)
                elif has_static_collider and (rb_a is None) != (rb_b is None):
                    child_rb = rb_a if rb_a is not None else rb_b
                    if child_rb is not None:
                        joint_constrained.add(child_rb)
                jdef = pjoints[ji]
                limits = jdef.get("limits", []) if isinstance(jdef, dict) else []
                limit_bad = False
                for lim in limits:
                    lo_v = lim.get("min") if isinstance(lim, dict) else None
                    hi_v = lim.get("max") if isinstance(lim, dict) else None
                    if (
                        (lo_v is not None and not _is_number(lo_v))
                        or (hi_v is not None and not _is_number(hi_v))
                        or (lo_v is not None and hi_v is not None and float(lo_v) > float(hi_v) + 1e-6)
                    ):
                        limit_bad = True
                if limit_bad or (
                    parsed is not None
                    and (
                        (ni in world and _point_to_aabb_distance(world[ni][:3, 3], low, high) > max_joint_dist)
                        or (cn in world and _point_to_aabb_distance(world[cn][:3, 3], low, high) > max_joint_dist)
                    )
                ):
                    bad_joints += 1

    for ni in range(len(nodes)):
        pext = pext_of(ni)
        if "collider" in pext:
            col = pext["collider"]
            geom = col.get("geometry") if isinstance(col, dict) else None
            if not isinstance(geom, dict):
                broken_phys.append("invalid collider geometry")
            else:
                if "shape" in geom and (not _is_int(geom["shape"]) or not (0 <= geom["shape"] < len(shapes))):
                    broken_phys.append("collider references missing shape")
                if "node" in geom and (not _is_int(geom["node"]) or not (0 <= geom["node"] < len(nodes))):
                    broken_phys.append("collider references missing node")
        if "motion" in pext:
            mot = pext["motion"]
            if not isinstance(mot, dict):
                broken_phys.append("invalid motion block")
                continue
            if not mot.get("isKinematic"):
                has_dyn = True
                mass = mot.get("mass")
                if not _is_number(mass) or float(mass) <= 0.0:
                    broken_phys.append("dynamic body has missing or non-positive mass")
                else:
                    tot_mass += float(mass)
                sub = subtree(ni)
                has_col = any("collider" in pext_of(k) for k in sub if nearest_rb(k) == ni)
                if not has_col and ni not in joint_constrained:
                    missing_col += 1

    out: list[Finding] = []
    if broken_phys:
        out.append(
            Finding(
                check="broken physics",
                severity="fail",
                message=f"{len(broken_phys)} physics error(s), e.g. {broken_phys[0]}.",
            )
        )
    if missing_col:
        out.append(
            Finding(
                check="missing collider",
                severity="fail",
                message=f"{missing_col} dynamic rigid body node(s) have no collider or joint.",
            )
        )
    if has_dyn and tot_mass > 0.0 and parsed is not None:
        w, h, d = parsed.size
        vol = w * h * d
        if vol > 1e-9:
            density = tot_mass / vol
            if density > DENSITY_MAX_KG_M3 or density < DENSITY_MIN_KG_M3:
                out.append(
                    Finding(
                        check="absurd physics mass",
                        severity="fail",
                        message=f"Total mass {tot_mass:.3g} kg over {vol:.3g} m3 implies {density:.3g} kg/m3.",
                    )
                )
    if bad_joints:
        out.append(
            Finding(
                check="broken joint",
                severity="fail",
                message=f"{bad_joints} joint(s) have invalid targets, limits, or anchor positions.",
            )
        )
    return out


def whole_only(doc: dict[str, Any]) -> list[Finding]:
    """Clips that move everything as one block: each animated node has all active-scene meshes under it."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    active = _active_node_indices(doc)

    def meshes(root: int) -> set[int]:
        seen: set[int] = set()
        found: set[int] = set()
        stack = [root]
        while stack:
            i = stack.pop()
            if not _is_int(i) or not (0 <= i < len(nodes)) or i in seen:
                continue
            seen.add(i)
            if i in active and "mesh" in nodes[i]:
                found.add(i)
            stack.extend(nodes[i].get("children", []))
        return found

    everything = {i for i in active if "mesh" in nodes[i]}
    rigid: list[str] = []
    for clip in doc.get("animations", []):
        if not isinstance(clip, dict):
            return [Finding(check="malformed animation", severity="fail", message="Animation entry is not an object.")]
        channels = clip.get("channels")
        if not isinstance(channels, list):
            return [
                Finding(
                    check="malformed animation",
                    severity="fail",
                    message=f"Animation {clip.get('name', 'clip')!r} is missing its channels list.",
                )
            ]
        moved: list[int] = []
        for ch in channels:
            if not isinstance(ch, dict) or not isinstance(ch.get("target"), dict):
                return [
                    Finding(
                        check="malformed animation",
                        severity="fail",
                        message=f"Animation {clip.get('name', 'clip')!r} has a channel without a target.",
                    )
                ]
            target_node = ch["target"].get("node")
            if _is_int(target_node):
                moved.append(target_node)
        if moved and everything and all(meshes(i) == everything for i in moved):
            rigid.append(str(clip.get("name", "clip")))
    if not rigid:
        return []
    return [
        Finding(
            check="moves as one block",
            severity="warn",
            message=f"Only the whole model moves in: {', '.join(rigid)}. No part of it moves against another.",
        )
    ]


def check(data: bytes, *, real_size: bool = False) -> list[Finding]:
    """The fast deterministic checks, for any self-contained GLB."""
    try:
        doc, binary = gltf.split_glb(data)
        model = gltf.Glb.from_parts(doc, binary)
    except gltf.ModelError as e:
        return [Finding(check="unreadable geometry", severity="fail", message=str(e))]
    raw = (
        geometry(doc, binary, model=model)
        + inside_out(doc, binary)
        + whole_only(doc)
        + bloat(doc, binary, model=model)
        + coplanar_sheets(doc, binary, model=model)
        + stray_debris(doc, binary, model=model)
        + placement(doc, binary, real_size=real_size, model=model)
        + draw_calls(doc, binary, model=model)
        + textures(doc, binary, real_size=real_size, model=model)
        + physics(doc, binary, model=model)
    )
    seen: set[str] = set()
    out: list[Finding] = []
    for f in raw:
        if f.check not in seen:
            seen.add(f.check)
            out.append(f)
    return out


def check_level(full_data: bytes, lighter_data: bytes, level: str = "medium") -> list[Finding]:
    """Verify a derived LOD stays wound outward and retains surface area globally and on every major side."""
    try:
        fdoc, fbin = gltf.split_glb(full_data)
        fmodel = gltf.Glb.from_parts(fdoc, fbin)
    except gltf.ModelError as e:
        return [Finding(check="unreadable geometry", severity="fail", message=str(e))]
    try:
        ldoc, lbin = gltf.split_glb(lighter_data)
        lmodel = gltf.Glb.from_parts(ldoc, lbin)
    except gltf.ModelError as e:
        return [Finding(check=f"{level} unreadable geometry", severity="fail", message=str(e))]
    out: list[Finding] = []
    for f in inside_out(ldoc, lbin):
        out.append(Finding(check=f"{level} inside out", severity="fail", message=f.message))
    _, full_area, full_dirs, _ = _surface_stats(fdoc, fbin, model=fmodel)
    _, light_area, light_dirs, _ = _surface_stats(ldoc, lbin, model=lmodel)
    if full_area > 0.0:
        kept = light_area / full_area
        if kept < MEDIUM_AREA_KEPT:
            out.append(
                Finding(
                    check=f"broken {level} level",
                    severity="fail",
                    message=f"The {level} copy keeps only {kept * 100:.0f}% of the model's surface area.",
                )
            )
        else:
            worst_dir = ""
            worst_ratio = 1.0
            for _, pos_name, neg_name in _DIRECTIONS:
                for side in (pos_name, neg_name):
                    side_full = full_dirs.get(side, 0.0)
                    if side_full < full_area * MEDIUM_SIDE_MIN_SHARE:
                        continue
                    ratio = light_dirs.get(side, 0.0) / side_full
                    if ratio < MEDIUM_SIDE_KEPT and ratio < worst_ratio:
                        worst_dir, worst_ratio = side, ratio
            if worst_dir:
                out.append(
                    Finding(
                        check=f"broken {level} level",
                        severity="fail",
                        message=f"The {level} copy lost {(1.0 - worst_ratio) * 100:.0f}% of its {worst_dir} side.",
                    )
                )
    return out


def check_render(
    full_data: bytes,
    lighter_data: bytes | None = None,
    *,
    size: int = RENDER_SIZE,
    level: str = "medium",
) -> list[Finding]:
    """Render front, back, and side thumbnails to catch blank/flat renders and visual LOD mismatches."""
    try:
        full_model = gltf.Glb(full_data)
    except gltf.ModelError as e:
        return [Finding(check="unreadable geometry", severity="fail", message=str(e))]
    med_model: gltf.Glb | None = None
    if lighter_data is not None:
        try:
            med_model = gltf.Glb(lighter_data)
        except gltf.ModelError as e:
            return [Finding(check=f"{level} unreadable geometry", severity="fail", message=str(e))]

    frame = still._bounds_frame(full_model)
    covs: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    worst_lod: tuple[float, float, str] | None = None

    for vname, yaw, pitch in RENDER_VIEWS:
        cam = still.camera(yaw, pitch)
        try:
            full_png = still.draw(full_model, size, view=cam, frame=frame)
        except (OSError, ValueError) as e:
            return [Finding(check="corrupt texture", severity="fail", message=f"Render failed: {e}")]
        with Image.open(io.BytesIO(full_png)) as f_pil:
            img_f = np.asarray(f_pil.convert("RGBA"), dtype=np.float32) / 255.0
        af = img_f[..., 3]
        covs.append(float((af > 0.1).mean()))
        vis = img_f[af > 0.5, :3]
        if len(vis):
            means.append(float(vis.mean()))
            stds.append(float(vis.std()))
        else:
            means.append(0.0)
            stds.append(0.0)
        if med_model is not None:
            try:
                med_png = still.draw(med_model, size, view=cam, frame=frame)
            except (OSError, ValueError) as e:
                return [Finding(check=f"{level} corrupt texture", severity="fail", message=f"Render failed: {e}")]
            with Image.open(io.BytesIO(med_png)) as m_pil:
                img_m = np.asarray(m_pil.convert("RGBA"), dtype=np.float32) / 255.0
            am = img_m[..., 3]
            union = (af > 0.1) | (am > 0.1)
            if union.any():
                pf = np.concatenate([img_f[..., :3] * af[..., None], af[..., None]], axis=-1)
                pm = np.concatenate([img_m[..., :3] * am[..., None], am[..., None]], axis=-1)
                rgba_diff = float(np.abs(pf[union] - pm[union]).mean())
                alpha_diff = float(np.abs(af[union] - am[union]).mean())
                if rgba_diff > RENDER_LOD_RGBA_DIFF or alpha_diff > RENDER_LOD_ALPHA_DIFF:
                    score = max(rgba_diff / RENDER_LOD_RGBA_DIFF, alpha_diff / RENDER_LOD_ALPHA_DIFF)
                    if worst_lod is None or score > max(
                        worst_lod[0] / RENDER_LOD_RGBA_DIFF, worst_lod[1] / RENDER_LOD_ALPHA_DIFF
                    ):
                        worst_lod = (rgba_diff, alpha_diff, vname)

    out: list[Finding] = []
    if max(covs) < RENDER_BLANK_MAX_COV or min(covs) < RENDER_BLANK_MIN_COV:
        out.append(
            Finding(
                check="blank render",
                severity="fail",
                message=f"Render covers only {min(covs) * 100:.2f}% to {max(covs) * 100:.2f}% of the frame.",
            )
        )
    elif (max(means) < RENDER_DARK_MEAN and max(stds) < RENDER_DARK_STD) or max(stds) < RENDER_FLAT_STD:
        out.append(
            Finding(
                check="flat render",
                severity="warn",
                message=f"Render looks nearly flat or black (max brightness {max(means):.3f}, spread {max(stds):.3f}).",
            )
        )
    if worst_lod is not None:
        rgba_diff, alpha_diff, vname = worst_lod
        out.append(
            Finding(
                check="visual LOD mismatch",
                severity="fail",
                message=(
                    f"The {level} copy differs visibly from full on the {vname} view "
                    f"(RGBA diff {rgba_diff:.3f}, alpha diff {alpha_diff:.3f})."
                ),
            )
        )
    return out


def check_looks(data: bytes) -> list[Finding]:
    """Verify the derived WebGPU light preview stays smaller than the browser's medium scene."""
    from strata_python.model3d.looks import light as looks_light
    from strata_python.model3d.looks import scene as scenes_3d

    light_scene = scenes_3d.prepare([scenes_3d.Thing(data)])
    try:
        med_scene = scenes_3d.prepare([scenes_3d.Thing(data)], moves=True)
    except ValueError:
        med_scene = light_scene
    med = looks_light.detailed(med_scene, "medium")
    lit = looks_light.detailed(light_scene, "light")
    if lit.facts["corners"] > med.facts["corners"] or len(lit.data) > len(med.data):
        return [
            Finding(
                check="bloated light preview",
                severity="warn",
                message=(
                    f"The light WebGPU preview ({lit.facts['corners'] // 3:,} triangles, {len(lit.data):,} bytes) "
                    f"is heavier than medium ({med.facts['corners'] // 3:,} triangles, {len(med.data):,} bytes)."
                ),
            )
        ]
    return []


def wasted(data: bytes) -> list[Finding]:
    """The slow ones (seconds a model): triangles paid for and not seen."""
    found = waste.total(waste.audit(data))
    n = found.triangles or 1
    out: list[Finding] = []
    for check_name, count, limit, words in (
        ("spare triangles", found.spare, SPARE, "could go without any surface visibly moving"),
        ("flat or doubled", found.empty + found.doubled, STRAY, "have no area or are drawn twice"),
        ("hidden", found.hidden, SPARE, "are never seen from any side"),
    ):
        if count / n > limit:
            out.append(
                Finding(
                    check=check_name, severity="warn", message=f"{count:,} of {found.triangles:,} triangles {words}."
                )
            )
    return out
