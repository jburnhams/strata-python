"""OpenUSD adapters, coordinate transforms, hollow drawer colliders, validation, and stage slicing.

Uses lazy `pxr` imports so `strata-python` keeps working without the optional `usd` extra (`pip install
'strata-python[usd]'`). Handles the real-world quirks observed on `nvidia/simready-assets`:
- `instanceable = true` prototypes are traversed via `Usd.TraverseInstanceProxies()`;
- `.usd`/`.usdz` paths are resolved with `Path(...).resolve()` before opening;
- `Z-up` robotics/CAD stages convert cleanly to Strata's canonical RH `Y-up` metre frame (`+Z` front);
- `approx = sdf` drawer colliders expand into offset-preserving 5-box compound colliders + `UsableVolume`;
- `validate_stage` rejects leaked absolute asset paths (including `AssetArray` and time-sampled attrs),
  unresolvable relative refs, and duplicate `strata:instanceId`s;
- `glb_to_usd` / `write_world_stage` build stages in memory and export atomically only after validation passes."""

# pxr (OpenUSD) ships C++ bindings without full stubs; boundaries are typed cleanly.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingImports=false, reportMissingTypeStubs=false, reportAttributeAccessIssue=false, reportPrivateUsage=false

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.model3d import gltf
from strata_python.model3d.placement import UsableVolume

if TYPE_CHECKING:
    from strata_python.model3d.normalize import NormalizationReport, TextureFormat
    from strata_python.model3d.simplify import SimplifyReport

SIMREADY_IGNORE_PATTERNS: tuple[str, ...] = ("**/source_assets/**", "*.exr", "*.hdr", "*.tga", "*.tif", "*.tiff")

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Json = dict[str, Any]

_PHYSICS_EXT = "KHR_physics_rigid_bodies"
_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")


def _round_num(v: float) -> float:
    return 0.0 if v == 0.0 else float(f"{v:.6g}")


def _pmat_tuple(spec: PhysicsMaterialSpec | None) -> tuple[float, float, float]:
    if spec is None:
        return (0.6, 0.5, 0.2)
    sf = 0.6 if spec.static_friction is None else spec.static_friction
    df = 0.5 if spec.dynamic_friction is None else spec.dynamic_friction
    rs = 0.2 if spec.restitution is None else spec.restitution
    return (_round_num(sf), _round_num(df), _round_num(rs))


def _joint_khr_limits(
    kind: Literal["prismatic", "revolute", "fixed"], lo: float | None, hi: float | None
) -> list[Json]:
    lock: Json = {"min": 0.0, "max": 0.0}
    if kind == "fixed":
        return [{"linearAxes": [0, 1, 2], **lock}, {"angularAxes": [0, 1, 2], **lock}]
    if kind == "prismatic":
        limits: list[Json] = [{"linearAxes": [1, 2], **lock}, {"angularAxes": [0, 1, 2], **lock}]
        if lo is not None or hi is not None:
            entry: Json = {"linearAxes": [0]}
            if lo is not None and hi is not None:
                entry["min"], entry["max"] = _round_num(min(lo, hi)), _round_num(max(lo, hi))
            elif lo is not None:
                entry["min"] = _round_num(lo)
            elif hi is not None:
                entry["max"] = _round_num(hi)
            limits.insert(0, entry)
        return limits
    limits = [{"linearAxes": [0, 1, 2], **lock}, {"angularAxes": [1, 2], **lock}]
    if lo is not None and hi is not None:
        lo_v, hi_v = (lo, hi) if lo <= hi else (hi, lo)
        if hi_v - lo_v < 360.0 - 1e-3:
            limits.append(
                {
                    "angularAxes": [0],
                    "min": _round_num(math.radians(lo_v)),
                    "max": _round_num(math.radians(hi_v)),
                }
            )
    return limits


def _pxr() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade
    except ImportError as exc:
        raise ImportError(
            "OpenUSD helpers require the optional 'usd' extra: install with `pip install 'strata-python[usd]'`."
        ) from exc
    return Usd, UsdGeom, UsdPhysics, UsdShade, UsdSemantics, Sdf, Gf


class CoordinateFrame(ApiModel):
    """Explicit coordinate convention carried by every OpenUSD stage, GLB conversion, and slice manifest."""

    up_axis: Literal["Y", "Z"] = "Y"
    handedness: Literal["right", "left"] = "right"
    meters_per_unit: float = Field(default=1.0, gt=0.0)
    front_axis: Literal["+Z", "-Z", "+X", "+Y"] = "+Z"


def to_canonical_pos(pos: Vec3, source: CoordinateFrame) -> Vec3:
    """Convert `pos` from `source` into canonical RH `Y-up` metres."""
    x, y, z = (coord * source.meters_per_unit for coord in pos)
    if source.handedness == "left":
        x = -x
    if source.up_axis == "Z":
        return (x, z, -y)
    return (x, y, z)


def from_canonical_pos(pos: Vec3, target: CoordinateFrame) -> Vec3:
    """Convert canonical RH `Y-up` metres into `target` frame coordinates."""
    x, y, z = pos
    if target.up_axis == "Z":
        x, y, z = (x, -z, y)
    if target.handedness == "left":
        x = -x
    inv = 1.0 / target.meters_per_unit
    return (x * inv, y * inv, z * inv)


def to_canonical_axis(axis: Vec3, source: CoordinateFrame) -> Vec3:
    """Rotate/mirror a direction vector from `source` into canonical RH `Y-up` (no unit scaling)."""
    x, y, z = axis
    if source.handedness == "left":
        x = -x
    if source.up_axis == "Z":
        return (x, z, -y)
    return (x, y, z)


def from_canonical_axis(axis: Vec3, target: CoordinateFrame) -> Vec3:
    """Rotate/mirror a direction vector from canonical RH `Y-up` into `target` (no unit scaling)."""
    x, y, z = axis
    if target.up_axis == "Z":
        x, y, z = (x, -z, y)
    if target.handedness == "left":
        x = -x
    return (x, y, z)


def to_engine_pos(canonical: Vec3) -> Vec3:
    """Canonical RH `Y-up` -> `ignifx` / Babylon Lite LH `Y-up` (mirrors X)."""
    return (-canonical[0], canonical[1], canonical[2])


def to_engine_axis(canonical_axis: Vec3) -> Vec3:
    """Canonical joint axis -> `ignifx` LH `Y-up` axis (mirrors X)."""
    return (-canonical_axis[0], canonical_axis[1], canonical_axis[2])


def to_engine_yaw_deg(yaw_deg: float) -> float:
    """Canonical RH yaw around +Y (deg) -> `ignifx` LH yaw around +Y (deg)."""
    return -yaw_deg


def to_engine_hinge_limits(lower: float, upper: float) -> tuple[float, float]:
    """Canonical revolute hinge limits `[lo, hi]` -> `ignifx` LH limits `[-hi, -lo]`."""
    return (-upper, -lower)


class ColliderBox(ApiModel):
    """Axis-aligned solid collider box in `UsdBindings.frame` units."""

    id: str
    center: Vec3
    size: Vec3


def hollow_drawer_boxes(
    width_m: float,
    height_m: float,
    depth_m: float,
    wall_thickness_m: float = 0.02,
    *,
    offset: Vec3 = (0.0, 0.0, 0.0),
) -> tuple[list[ColliderBox], UsableVolume]:
    """Build 5-box compound collider geometry (bottom + 4 walls) and inner `UsableVolume` in frame units.

    `offset` specifies `(center_x, bottom_y, center_z)` so off-center drawers retain their local bounds."""
    if min(width_m, height_m, depth_m, wall_thickness_m) <= 0.0:
        raise ValueError("Drawer dimensions and wall_thickness_m must be positive.")
    ox, oy, oz = offset
    t = min(wall_thickness_m, min(width_m, depth_m) * 0.25, height_m * 0.4)
    inner_w = width_m - 2.0 * t
    inner_d = depth_m - 2.0 * t
    inner_h = height_m - t
    boxes = [
        ColliderBox(id="bottom", center=(ox, oy + t * 0.5, oz), size=(width_m, t, depth_m)),
        ColliderBox(id="left", center=(ox - (width_m - t) * 0.5, oy + height_m * 0.5, oz), size=(t, height_m, depth_m)),
        ColliderBox(
            id="right", center=(ox + (width_m - t) * 0.5, oy + height_m * 0.5, oz), size=(t, height_m, depth_m)
        ),
        ColliderBox(id="back", center=(ox, oy + height_m * 0.5, oz - (depth_m - t) * 0.5), size=(inner_w, height_m, t)),
        ColliderBox(
            id="front", center=(ox, oy + height_m * 0.5, oz + (depth_m - t) * 0.5), size=(inner_w, height_m, t)
        ),
    ]
    volume = UsableVolume(
        center=(round(ox, 6), round(oy + t + inner_h * 0.5, 6), round(oz, 6)),
        size=(round(inner_w, 6), round(inner_h, 6), round(inner_d, 6)),
    )
    return boxes, volume


class StageIssue(ApiModel):
    """One validation issue found by `validate_stage`."""

    path: str
    code: str
    message: str


class StageValidationReport(ApiModel):
    """Result of offline OpenUSD stage validation."""

    ok: bool
    up_axis: str
    meters_per_unit: float
    instance_count: int
    issues: list[StageIssue] = Field(default_factory=list[StageIssue])


def _is_forbidden_asset_path(raw: str) -> bool:
    return raw.startswith(("/", "\\", "http://", "https://", "file:")) or bool(_WINDOWS_ABS.match(raw))


def _check_asset_ref(raw: str, owner_dir: Path | None, prim_path: str, issues: list[StageIssue]) -> None:
    if not raw:
        return
    if _is_forbidden_asset_path(raw):
        issues.append(StageIssue(path=prim_path, code="absolute_path", message=f"Forbidden absolute path: {raw!r}."))
        return
    if owner_dir is not None:
        candidate = (owner_dir / raw).resolve()
        if not candidate.exists():
            issues.append(
                StageIssue(path=prim_path, code="missing_asset", message=f"Relative asset ref not found: {raw!r}.")
            )


def _layer_dir(layer: Any) -> Path | None:
    real = str(getattr(layer, "realPath", "") or "")
    return Path(real).resolve().parent if real else None


def _open_stage(stage_path: str | Path) -> Any:
    Usd, *_ = _pxr()
    resolved = Path(stage_path).resolve()
    if not resolved.exists():
        raise ValueError(f"Could not open OpenUSD stage: {resolved}")
    stage = Usd.Stage.Open(str(resolved))
    if stage is None:
        raise ValueError(f"Could not open OpenUSD stage: {resolved}")
    return stage


def _iter_asset_values(attr: Any, Sdf: Any) -> list[str]:
    tname = attr.GetTypeName()
    if tname not in {Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray}:
        return []
    times: list[Any] = [None, *attr.GetTimeSamples()]
    paths: list[str] = []
    for t in times:
        val = attr.Get() if t is None else attr.Get(t)
        if val is None:
            continue
        if tname == Sdf.ValueTypeNames.AssetArray:
            paths.extend(str(item.path) for item in val if item is not None and str(item.path))
        elif str(val.path):
            paths.append(str(val.path))
    return paths


def validate_stage(stage_or_path: Any) -> StageValidationReport:
    """Validate portability, unit/axis metadata, relative refs (incl. arrays & time samples), and unique IDs."""
    Usd, UsdGeom, _UsdPhysics, _UsdShade, _UsdSemantics, Sdf, _Gf = _pxr()
    stage = _open_stage(stage_or_path) if isinstance(stage_or_path, (str, Path)) else stage_or_path

    issues: list[StageIssue] = []
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    if up_axis not in {"Y", "Z"}:
        issues.append(StageIssue(path="/", code="bad_up_axis", message=f"Unsupported upAxis: {up_axis!r}."))
    if not math.isfinite(mpu) or mpu <= 0.0:
        issues.append(StageIssue(path="/", code="bad_units", message=f"Invalid metersPerUnit: {mpu}."))

    for layer in stage.GetUsedLayers():
        ldir = _layer_dir(layer)
        for sub in layer.subLayerPaths:
            _check_asset_ref(str(sub), ldir, f"layer:{layer.identifier}", issues)

    seen_ids: set[str] = set()
    instance_count = 0
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            instance_count += 1
        prim_path = str(prim.GetPath())
        for spec in prim.GetPrimStack():
            ldir = _layer_dir(spec.layer)
            if spec.hasReferences:
                for ref in spec.referenceList.GetAddedOrExplicitItems():
                    _check_asset_ref(str(ref.assetPath), ldir, prim_path, issues)
            if spec.hasPayloads:
                for pay in spec.payloadList.GetAddedOrExplicitItems():
                    _check_asset_ref(str(pay.assetPath), ldir, prim_path, issues)
        for attr in prim.GetAttributes():
            asset_paths = _iter_asset_values(attr, Sdf)
            if asset_paths:
                owner = None
                for prop_spec in attr.GetPropertyStack():
                    owner = _layer_dir(prop_spec.layer)
                    if owner is not None:
                        break
                for raw_path in asset_paths:
                    _check_asset_ref(raw_path, owner, f"{prim_path}.{attr.GetName()}", issues)
        inst_attr = prim.GetAttribute("strata:instanceId")
        if inst_attr and inst_attr.HasValue():
            inst_id = str(inst_attr.Get())
            if inst_id in seen_ids:
                issues.append(
                    StageIssue(
                        path=prim_path, code="duplicate_instance_id", message=f"Duplicate instanceId {inst_id!r}."
                    )
                )
            seen_ids.add(inst_id)

    return StageValidationReport(
        ok=not issues,
        up_axis=up_axis,
        meters_per_unit=mpu,
        instance_count=instance_count,
        issues=issues,
    )


def _read_accessor(doc: Json, binary: bytes, index: int) -> np.ndarray[Any, Any]:
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = gltf.WIDTHS[a["type"]]
    dtype = np.dtype(gltf.COMPONENTS[a["componentType"]])
    start = int(view.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
    stride = int(view.get("byteStride", width * dtype.itemsize))
    count = int(a["count"])
    raw = np.frombuffer(binary, np.uint8, count=stride * (count - 1) + width * dtype.itemsize, offset=start)
    rows = np.lib.stride_tricks.sliding_window_view(raw, width * dtype.itemsize)[::stride]
    return np.frombuffer(rows.tobytes(), dtype).reshape(count, width)


def _safe_usd_name(raw: str, fallback: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", raw).strip("_")
    if not clean or clean[0].isdigit():
        return fallback
    return clean


def _contains_texture_ref(obj: Any) -> bool:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                return True
            if isinstance(value, (dict, list)) and _contains_texture_ref(value):
                return True
    elif isinstance(obj, list):
        return any(_contains_texture_ref(item) for item in obj)
    return False


def _has_textured_materials(doc: Json) -> bool:
    return any(_contains_texture_ref(mat) for mat in doc.get("materials", []))


def _iter_scene_mesh_nodes(doc: Json) -> list[tuple[int, int, np.ndarray[Any, Any]]]:
    """Return `(node_idx, mesh_idx, world_matrix_4x4)` traversing `scenes`/`nodes`, or identity per mesh."""
    nodes: list[Json] = doc.get("nodes", [])
    if not nodes:
        return [(i, i, np.eye(4, dtype=np.float64)) for i in range(len(doc.get("meshes", [])))]

    out: list[tuple[int, int, np.ndarray[Any, Any]]] = []

    def walk(node_idx: int, parent_mat: np.ndarray[Any, Any]) -> None:
        node = nodes[node_idx]
        world = parent_mat @ gltf._matrix(node)
        if "mesh" in node:
            out.append((node_idx, int(node["mesh"]), world))
        for child_idx in node.get("children", []):
            walk(int(child_idx), world)

    scenes: list[Json] = doc.get("scenes", [])
    scene_idx = int(doc.get("scene", 0))
    roots = scenes[scene_idx].get("nodes", []) if 0 <= scene_idx < len(scenes) else list(range(len(nodes)))
    for root_idx in roots:
        walk(int(root_idx), np.eye(4, dtype=np.float64))
    return out


def _transform_normal(vec: Vec3, mat3: np.ndarray[Any, Any]) -> Vec3:
    try:
        inv_t = np.linalg.inv(mat3).T
        transformed = inv_t @ np.asarray(vec, dtype=np.float64)
    except np.linalg.LinAlgError:
        transformed = mat3 @ np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(transformed))
    if norm > 1e-12:
        transformed = transformed / norm
    return (float(transformed[0]), float(transformed[1]), float(transformed[2]))


def glb_to_usd(
    glb_bytes: bytes,
    usd_path: str | Path,
    *,
    concept_id: str | None = None,
    instance_id: str | None = None,
    material_semantics: Mapping[str, str] | None = None,
    frame: CoordinateFrame | None = None,
    allow_drop_textures: bool = False,
) -> Path:
    """Convert a plain/scalar GLB into an OpenUSD stage atomically (rejecting left-handed frames & textures by default)."""
    Usd, UsdGeom, _UsdPhysics, UsdShade, UsdSemantics, Sdf, Gf = _pxr()
    out_frame = CoordinateFrame() if frame is None else frame
    if out_frame.handedness != "right":
        raise ValueError("OpenUSD stages must be right-handed; convert left-handed coordinates at runtime.")

    doc, binary = gltf.split_glb(glb_bytes)
    if not allow_drop_textures and _has_textured_materials(doc):
        raise ValueError(
            "GLB contains textured materials; run normalize.generalize_materials() first or pass allow_drop_textures=True."
        )

    out_path = Path(usd_path).resolve()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y if out_frame.up_axis == "Y" else UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, out_frame.meters_per_unit)

    root = UsdGeom.Xform.Define(stage, "/RootNode")
    stage.SetDefaultPrim(root.GetPrim())
    if concept_id:
        sem = UsdSemantics.LabelsAPI.Apply(root.GetPrim(), "strata")
        sem.CreateLabelsAttr().Set([concept_id])
    if instance_id:
        root.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(instance_id)

    mats_scope = UsdGeom.Scope.Define(stage, "/RootNode/Materials")
    usd_mats: list[Any] = []
    for mid, mat in enumerate(doc.get("materials", [])):
        mname = _safe_usd_name(str(mat.get("name") or ""), f"mat_{mid}")
        mpath = f"{mats_scope.GetPath()}/{mname}_{mid}"
        usd_mat = UsdShade.Material.Define(stage, mpath)
        shader = UsdShade.Shader.Define(stage, f"{mpath}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        pbr = mat.get("pbrMetallicRoughness", {})
        # glTF 2.0 specification defaults for omitted scalar factors.
        bc = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(bc[0]), float(bc[1]), float(bc[2]))
        )
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(bc[3]))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(pbr.get("metallicFactor", 1.0)))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(pbr.get("roughnessFactor", 1.0)))
        usd_mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        sem_tag = (material_semantics or {}).get(str(mat.get("name") or "")) or (mat.get("extras") or {}).get(
            "strata_material"
        )
        if sem_tag:
            msem = UsdSemantics.LabelsAPI.Apply(usd_mat.GetPrim(), "material")
            msem.CreateLabelsAttr().Set([str(sem_tag)])
        usd_mats.append(usd_mat)

    geom_scope = UsdGeom.Scope.Define(stage, "/RootNode/Geometry")
    meshes = doc.get("meshes", [])
    for node_i, mesh_i, world_mat in _iter_scene_mesh_nodes(doc):
        mesh = meshes[mesh_i]
        lin3 = world_mat[:3, :3]
        for prim_i, prim in enumerate(mesh.get("primitives", [])):
            mode = int(prim.get("mode", 4))
            if mode != 4:
                raise ValueError(f"Unsupported glTF primitive mode {mode}; expected TRIANGLES (4).")
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pts_raw = _read_accessor(doc, binary, int(attrs["POSITION"])).astype(np.float64)
            ones = np.ones((pts_raw.shape[0], 1), dtype=np.float64)
            pts_world = (np.hstack([pts_raw, ones]) @ world_mat.T)[:, :3]
            pts = [Gf.Vec3f(*from_canonical_pos((float(p[0]), float(p[1]), float(p[2])), out_frame)) for p in pts_world]
            if "indices" in prim:
                idx = _read_accessor(doc, binary, int(prim["indices"])).reshape(-1).astype(int)
            else:
                idx = np.arange(len(pts), dtype=int)
            tri_count = len(idx) // 3
            face_indices = idx[: tri_count * 3].tolist()
            if float(np.linalg.det(lin3)) < 0.0:
                flipped: list[int] = []
                for k in range(0, len(face_indices), 3):
                    flipped.extend((face_indices[k], face_indices[k + 2], face_indices[k + 1]))
                face_indices = flipped

            mesh_name = _safe_usd_name(str(mesh.get("name") or ""), "mesh")
            usd_mesh = UsdGeom.Mesh.Define(stage, f"{geom_scope.GetPath()}/{mesh_name}_n{node_i}_m{mesh_i}_p{prim_i}")
            usd_mesh.CreatePointsAttr(pts)
            usd_mesh.CreateFaceVertexCountsAttr([3] * tri_count)
            usd_mesh.CreateFaceVertexIndicesAttr(face_indices)
            if "NORMAL" in attrs:
                nrm_raw = _read_accessor(doc, binary, int(attrs["NORMAL"])).astype(np.float64)
                nrms: list[Any] = []
                for n in nrm_raw:
                    world_n = _transform_normal((float(n[0]), float(n[1]), float(n[2])), lin3)
                    nrms.append(Gf.Vec3f(*from_canonical_axis(world_n, out_frame)))
                usd_mesh.CreateNormalsAttr(nrms)
                usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mat_idx = prim.get("material")
            if mat_idx is not None and 0 <= int(mat_idx) < len(usd_mats):
                UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(usd_mats[int(mat_idx)])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out_path))
    return out_path


class PhysicsMaterialSpec(ApiModel):
    """Physical surface parameters extracted from `UsdPhysics.MaterialAPI`."""

    path: str
    name: str
    static_friction: float | None = None
    dynamic_friction: float | None = None
    restitution: float | None = None
    density: float | None = None


class PhysicsBodySpec(ApiModel):
    """Rigid body, mass, and collider metadata extracted from `UsdPhysics` schemas."""

    prim_path: str
    name: str
    rigid_body: bool = False
    kinematic: bool = False
    collision_enabled: bool = False
    collision_approximation: str | None = None
    mass: float | None = None
    density: float | None = None
    center_of_mass: Vec3 | None = None
    diagonal_inertia: Vec3 | None = None
    physics_material: str | None = None


class JointDriveSpec(ApiModel):
    """Motor/spring drive parameters extracted from `UsdPhysics.DriveAPI`."""

    drive_type: Literal["force", "acceleration"] = "force"
    stiffness: float = 0.0
    damping: float = 0.0
    max_force: float | None = None
    target_position: float = 0.0
    target_velocity: float = 0.0


class PhysicsSummary(ApiModel):
    """Asset-level physics summary aggregated without double-counting nested mass prims."""

    total_mass_kg: float | None = None
    static_friction: float | None = None
    dynamic_friction: float | None = None
    restitution: float | None = None
    articulated: bool = False


class JointSpec(ApiModel):
    """Physics joint extracted from an OpenUSD stage (axes, anchors, and linear limits in `UsdBindings.frame` units)."""

    joint_id: str
    path: str
    kind: Literal["prismatic", "revolute", "fixed"]
    axis: Vec3 | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    local_pos0: Vec3 | None = None
    local_pos1: Vec3 | None = None
    local_rot0: Quat | None = None
    local_rot1: Quat | None = None
    drive: JointDriveSpec | None = None
    collision_enabled: bool = False
    body0: str | None = None
    body1: str | None = None


class InstanceBinding(ApiModel):
    """Semantic and physical metadata accompanying a converted OpenUSD instance (lengths in `UsdBindings.frame` units)."""

    instance_id: str | None = None
    concept_id: str | None = None
    prim_path: str
    material_semantics: list[str] = Field(default_factory=list[str])
    usable_volume: UsableVolume | None = None
    colliders: list[ColliderBox] = Field(default_factory=list[ColliderBox])


class UsdBindings(ApiModel):
    """Companion manifest emitted beside GLB bytes by `usd_to_glb`; all lengths/limits use `frame` units."""

    frame: CoordinateFrame = Field(default_factory=CoordinateFrame)
    instances: list[InstanceBinding] = Field(default_factory=list[InstanceBinding])
    joints: list[JointSpec] = Field(default_factory=list[JointSpec])
    material_semantics: dict[str, list[str]] = Field(default_factory=dict[str, list[str]])
    physics_materials: list[PhysicsMaterialSpec] = Field(default_factory=list[PhysicsMaterialSpec])
    physics_bodies: list[PhysicsBodySpec] = Field(default_factory=list[PhysicsBodySpec])
    filtered_collision_pairs: list[tuple[str, str]] = Field(default_factory=list[tuple[str, str]])
    physics: PhysicsSummary | None = None


@dataclass(frozen=True, slots=True)
class ConvertedGlb:
    """GLB bytes paired with extracted OpenUSD semantic/physics bindings."""

    glb: bytes
    bindings: UsdBindings


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _positive_finite_float(val: Any) -> float | None:
    f = _finite_float(val)
    return f if f is not None and f > 0.0 else None


def _frame_basis_matrix(source: CoordinateFrame, target: CoordinateFrame) -> np.ndarray[Any, Any]:
    cols: list[Vec3] = []
    for unit in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        cols.append(from_canonical_axis(to_canonical_axis(unit, source), target))
    return np.asarray(cols, dtype=np.float64).T


def _quat_to_matrix(q: Quat) -> np.ndarray[Any, Any]:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 0.0:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quat(m: np.ndarray[Any, Any]) -> Quat:
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return (
            float((m[2, 1] - m[1, 2]) / s),
            float((m[0, 2] - m[2, 0]) / s),
            float((m[1, 0] - m[0, 1]) / s),
            float(0.25 * s),
        )
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        return (
            float(0.25 * s),
            float((m[0, 1] + m[1, 0]) / s),
            float((m[0, 2] + m[2, 0]) / s),
            float((m[2, 1] - m[1, 2]) / s),
        )
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        return (
            float((m[0, 1] + m[1, 0]) / s),
            float(0.25 * s),
            float((m[1, 2] + m[2, 1]) / s),
            float((m[0, 2] - m[2, 0]) / s),
        )
    s = math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
    return (
        float((m[0, 2] + m[2, 0]) / s),
        float((m[1, 2] + m[2, 1]) / s),
        float(0.25 * s),
        float((m[1, 0] - m[0, 1]) / s),
    )


def _convert_usd_quat(gf_quat: Any, basis: np.ndarray[Any, Any]) -> Quat:
    im = gf_quat.GetImaginary()
    q_src: Quat = (float(im[0]), float(im[1]), float(im[2]), float(gf_quat.GetReal()))
    r_out = basis @ _quat_to_matrix(q_src) @ basis.T
    return _matrix_to_quat(r_out)


def _extract_joint_drive(prim: Any, is_prismatic: bool, scale_len: float) -> JointDriveSpec | None:
    prefix = "drive:linear:physics:" if is_prismatic else "drive:angular:physics:"
    names = ("type", "stiffness", "damping", "maxForce", "targetPosition", "targetVelocity")
    if not any((attr := prim.GetAttribute(prefix + name)) and attr.HasValue() for name in names):
        return None

    def _get(name: str) -> Any:
        attr = prim.GetAttribute(prefix + name)
        return attr.Get() if attr and attr.HasValue() else None

    raw_type = str(_get("type") or "force")
    drive_type: Literal["force", "acceleration"] = "acceleration" if raw_type == "acceleration" else "force"
    stiffness = _finite_float(_get("stiffness")) or 0.0
    damping = _finite_float(_get("damping")) or 0.0
    max_force = _finite_float(_get("maxForce"))
    target_pos = _finite_float(_get("targetPosition")) or 0.0
    target_vel = _finite_float(_get("targetVelocity")) or 0.0
    if is_prismatic:
        target_pos *= scale_len
        target_vel *= scale_len
    return JointDriveSpec(
        drive_type=drive_type,
        stiffness=stiffness,
        damping=damping,
        max_force=max_force,
        target_position=target_pos,
        target_velocity=target_vel,
    )


def _has_mass_ancestor(prim_path: str, mass_paths: set[str]) -> bool:
    parts = prim_path.split("/")
    return any("/".join(parts[:depth]) in mass_paths for depth in range(2, len(parts)))


def _summarize_physics(
    physics_bodies: Sequence[PhysicsBodySpec],
    physics_materials: Sequence[PhysicsMaterialSpec],
    joints: Sequence[JointSpec],
    has_articulation_root: bool,
) -> PhysicsSummary | None:
    if not (physics_bodies or physics_materials or joints):
        return None
    mass_paths = {b.prim_path for b in physics_bodies if b.mass is not None}
    root_masses = [
        b.mass for b in physics_bodies if b.mass is not None and not _has_mass_ancestor(b.prim_path, mass_paths)
    ]
    total_mass = round(sum(root_masses), 6) if root_masses else None

    bound_paths = {b.physics_material for b in physics_bodies if b.physics_material is not None}
    chosen_mats = [m for m in physics_materials if m.path in bound_paths] if bound_paths else list(physics_materials)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    static_f = _mean([m.static_friction for m in chosen_mats if m.static_friction is not None])
    dynamic_f = _mean([m.dynamic_friction for m in chosen_mats if m.dynamic_friction is not None])
    restit = _mean([m.restitution for m in chosen_mats if m.restitution is not None])
    articulated = has_articulation_root or any(j.kind != "fixed" for j in joints)
    return PhysicsSummary(
        total_mass_kg=total_mass,
        static_friction=static_f,
        dynamic_friction=dynamic_f,
        restitution=restit,
        articulated=articulated,
    )


def _axis_token_vec(axis_name: str) -> Vec3:
    if axis_name == "X":
        return (1.0, 0.0, 0.0)
    if axis_name == "Y":
        return (0.0, 1.0, 0.0)
    return (0.0, 0.0, 1.0)


def _read_labels(prim: Any, UsdSemantics: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for schema in prim.GetAppliedSchemas():
        if schema.startswith("SemanticsLabelsAPI:"):
            label_ns = schema.split(":", 1)[1]
            api = UsdSemantics.LabelsAPI(prim, label_ns)
            vals = api.GetLabelsAttr().Get()
            if vals:
                out[label_ns] = [str(v) for v in vals]
    return out


def _image_mime(raw: bytes) -> str:
    if raw[:4] == b"\x89PNG":
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _resolve_asset_file(attr: Any, asset_val: Any) -> Path | None:
    if asset_val is None:
        return None
    resolved = str(getattr(asset_val, "resolvedPath", "") or "")
    if resolved and Path(resolved).is_file():
        return Path(resolved).resolve()
    raw = str(getattr(asset_val, "path", "") or "")
    if not raw:
        return None
    for spec in attr.GetPropertyStack():
        real = str(getattr(spec.layer, "realPath", "") or "")
        if real:
            cand = (Path(real).resolve().parent / raw).resolve()
            if cand.is_file():
                return cand
    return None


def _get_uv_transform(tex_shader: Any, UsdShade: Any) -> tuple[tuple[float, float], float, tuple[float, float]]:
    st_in = tex_shader.GetInput("st")
    if not st_in or not st_in.HasConnectedSource():
        return (1.0, 1.0), 0.0, (0.0, 0.0)
    src = st_in.GetConnectedSource()
    if not src or not src[0]:
        return (1.0, 1.0), 0.0, (0.0, 0.0)
    node = UsdShade.Shader(src[0].GetPrim())
    if str(node.GetIdAttr().Get() or "") != "UsdTransform2d":
        return (1.0, 1.0), 0.0, (0.0, 0.0)
    sc_in, rot_in, tr_in = node.GetInput("scale"), node.GetInput("rotation"), node.GetInput("translation")
    sc = sc_in.Get() if sc_in else None
    rot = rot_in.Get() if rot_in else None
    tr = tr_in.Get() if tr_in else None
    scale = (float(sc[0]), float(sc[1])) if sc is not None else (1.0, 1.0)
    rotation = float(rot) if rot is not None else 0.0
    trans = (float(tr[0]), float(tr[1])) if tr is not None else (0.0, 0.0)
    return scale, rotation, trans


def _apply_uv_transform(
    uv: np.ndarray[Any, Any], scale: tuple[float, float], rot_deg: float, trans: tuple[float, float]
) -> np.ndarray[Any, Any]:
    u = uv[:, 0] * scale[0]
    v = uv[:, 1] * scale[1]
    if abs(rot_deg) > 1e-6:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        u, v = u * c - v * s, u * s + v * c
    u = u + trans[0]
    v = v + trans[1]
    return np.column_stack([u, 1.0 - v]).astype(np.float32)


# A box's corners counted from its -x -y -z one, x slowest, and its six sides seen from outside, anticlockwise.
_BOX_CORNERS = [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
_BOX_SIDES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
_BOX_SIDE_UVS = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
_BOX_NORMALS = [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]


def _display_colour_info(colour: Any, unbound: Json) -> Json:
    """The material of something painted with a `displayColor` and bound to none, one for each colour. The colour is
    linear, as glTF's is, whose factors stop at 1; paint is not metal."""
    rgb = [min(max(float(c), 0.0), 1.0) for c in colour]
    name = "colour-" + "-".join(f"{c!r}" for c in rgb)
    return unbound | {"key": name, "name": name, "base_color": [*rgb, 1.0], "metallic": 0.0, "roughness": 0.8}


def _extract_material_info(mat: Any, UsdShade: Any, UsdSemantics: Any) -> Json:
    if not mat or not mat.GetPrim():
        return {
            "key": "__default__",
            "name": "default",
            "base_color": [1.0, 1.0, 1.0, 1.0],
            "metallic": 1.0,
            "roughness": 1.0,
            "alpha_mode": "OPAQUE",
            "albedo_path": None,
            "orm_path": None,
            "normal_path": None,
            "uv_scale": (1.0, 1.0),
            "uv_rot": 0.0,
            "uv_trans": (0.0, 0.0),
            "semantic_tags": [],
            "wrap_repeat": True,
        }
    prim = mat.GetPrim()
    key = str(prim.GetPath())
    name = str(prim.GetName())
    sem_tags = _read_labels(prim, UsdSemantics).get("material", [])
    if not sem_tags:
        nv = prim.GetAttribute("omni:simready:nonvisual:base")
        if nv and nv.HasValue() and nv.Get():
            sem_tags = [str(nv.Get())]

    info: Json = {
        "key": key,
        "name": name,
        "base_color": [1.0, 1.0, 1.0, 1.0],
        "metallic": 0.0,
        "roughness": 0.5,
        "alpha_mode": "OPAQUE",
        "albedo_path": None,
        "orm_path": None,
        "normal_path": None,
        "uv_scale": (1.0, 1.0),
        "uv_rot": 0.0,
        "uv_trans": (0.0, 0.0),
        "semantic_tags": sem_tags,
        "wrap_repeat": True,
    }
    opacity_authored = False
    surf_out = mat.GetSurfaceOutput()
    surf = surf_out.GetConnectedSource() if surf_out else None
    if surf and surf[0]:
        sh = UsdShade.Shader(surf[0].GetPrim())
        dc = sh.GetInput("diffuseColor")
        if dc:
            if dc.HasConnectedSource():
                src = dc.GetConnectedSource()
                if src and src[0]:
                    ts = UsdShade.Shader(src[0].GetPrim())
                    f_in = ts.GetInput("file")
                    if f_in:
                        info["albedo_path"] = _resolve_asset_file(f_in.GetAttr(), f_in.Get())
                        info["uv_scale"], info["uv_rot"], info["uv_trans"] = _get_uv_transform(ts, UsdShade)
                        ws = ts.GetInput("wrapS")
                        if ws and ws.Get() and str(ws.Get()) in {"clamp", "black"}:
                            info["wrap_repeat"] = False
            elif dc.Get() is not None:
                v = dc.Get()
                info["base_color"][0], info["base_color"][1], info["base_color"][2] = (
                    float(v[0]),
                    float(v[1]),
                    float(v[2]),
                )
        op = sh.GetInput("opacity")
        if op and op.Get() is not None and not op.HasConnectedSource():
            a = float(op.Get())
            info["base_color"][3] = a
            opacity_authored = True
            if a < 0.99:
                info["alpha_mode"] = "BLEND"
        mt = sh.GetInput("metallic")
        if mt:
            if mt.HasConnectedSource():
                src = mt.GetConnectedSource()
                if src and src[0]:
                    ts = UsdShade.Shader(src[0].GetPrim())
                    f_in = ts.GetInput("file")
                    if f_in:
                        p = _resolve_asset_file(f_in.GetAttr(), f_in.Get())
                        if p is not None:
                            info["orm_path"] = p
                            info["metallic"] = 1.0
                            if info["uv_scale"] == (1.0, 1.0):
                                info["uv_scale"], info["uv_rot"], info["uv_trans"] = _get_uv_transform(ts, UsdShade)
            elif mt.Get() is not None:
                info["metallic"] = float(mt.Get())
        rg = sh.GetInput("roughness")
        if rg:
            if rg.HasConnectedSource():
                src = rg.GetConnectedSource()
                if src and src[0]:
                    ts = UsdShade.Shader(src[0].GetPrim())
                    f_in = ts.GetInput("file")
                    if f_in:
                        p = _resolve_asset_file(f_in.GetAttr(), f_in.Get())
                        if p is not None:
                            info["orm_path"] = p
                            info["roughness"] = 1.0
            elif rg.Get() is not None:
                info["roughness"] = float(rg.Get())
        nr = sh.GetInput("normal")
        if nr and nr.HasConnectedSource():
            src = nr.GetConnectedSource()
            if src and src[0]:
                ts = UsdShade.Shader(src[0].GetPrim())
                f_in = ts.GetInput("file")
                if f_in:
                    info["normal_path"] = _resolve_asset_file(f_in.GetAttr(), f_in.Get())
    else:
        mdl_out = mat.GetOutput("mdl:surface")
        mdl = mdl_out.GetConnectedSource() if mdl_out else None
        if mdl and mdl[0]:
            sh = UsdShade.Shader(mdl[0].GetPrim())
            dt = sh.GetInput("diffuse_texture")
            if dt and dt.Get() is not None:
                info["albedo_path"] = _resolve_asset_file(dt.GetAttr(), dt.Get())
            else:
                dc = sh.GetInput("diffuse_color_constant")
                if dc and dc.Get() is not None:
                    v = dc.Get()
                    info["base_color"][0], info["base_color"][1], info["base_color"][2] = (
                        float(v[0]),
                        float(v[1]),
                        float(v[2]),
                    )
            ot = sh.GetInput("ORM_texture")
            if ot and ot.Get() is not None:
                p = _resolve_asset_file(ot.GetAttr(), ot.Get())
                if p is not None:
                    info["orm_path"] = p
                    info["metallic"] = 1.0
                    info["roughness"] = 1.0
            else:
                mc = sh.GetInput("metallic_constant")
                rc = sh.GetInput("reflection_roughness_constant")
                if mc and mc.Get() is not None:
                    info["metallic"] = float(mc.Get())
                if rc and rc.Get() is not None:
                    info["roughness"] = float(rc.Get())
            nt = sh.GetInput("normalmap_texture")
            if nt and nt.Get() is not None:
                info["normal_path"] = _resolve_asset_file(nt.GetAttr(), nt.Get())
            opc = sh.GetInput("opacity_constant")
            if opc and opc.Get() is not None:
                a = float(opc.Get())
                info["base_color"][3] = a
                opacity_authored = True
                if a < 0.99:
                    info["alpha_mode"] = "BLEND"
            ts_in = sh.GetInput("texture_scale")
            if ts_in and ts_in.Get() is not None:
                s = ts_in.Get()
                info["uv_scale"] = (float(s[0]), float(s[1]))
            tt_in = sh.GetInput("texture_translate")
            if tt_in and tt_in.Get() is not None:
                t = tt_in.Get()
                info["uv_trans"] = (float(t[0]), float(t[1]))

    if "m_trans__glass" in name.lower() and not opacity_authored and info["alpha_mode"] == "OPAQUE":
        info["alpha_mode"] = "BLEND"
        info["base_color"] = [0.85, 0.93, 0.98, 0.3]
        info["roughness"] = 0.08
    return info


def _read_face_corner_array(
    values: Any,
    indices: Any | None,
    interp: str,
    face_vertex_indices: np.ndarray[Any, Any],
    face_counts: np.ndarray[Any, Any],
    dim: int,
) -> np.ndarray[Any, Any]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1, dim)
    n_corners = len(face_vertex_indices)
    n_faces = len(face_counts)
    if indices is not None and len(indices) > 0:
        arr = arr[np.asarray(indices, dtype=np.int64)]
    if interp == "faceVarying" and len(arr) == n_corners:
        return arr
    if interp in {"vertex", "varying"}:
        return arr[face_vertex_indices]
    if interp == "uniform" and len(arr) == n_faces:
        return np.repeat(arr, face_counts, axis=0)
    if interp == "constant" and len(arr) >= 1:
        return np.repeat(arr[:1], n_corners, axis=0)
    if len(arr) == n_corners:
        return arr
    if len(arr) > int(face_vertex_indices.max(initial=0)):
        return arr[face_vertex_indices]
    return np.zeros((n_corners, dim), dtype=np.float32)


def _ear_clip_polygon(face_indices: Sequence[int], pts: np.ndarray[Any, Any]) -> list[int]:
    """Ear-clip a possibly concave 3D polygon projected onto its best-fit plane."""
    if len(face_indices) == 3:
        return [int(face_indices[0]), int(face_indices[1]), int(face_indices[2])]
    poly = pts[list(face_indices)].astype(np.float64)
    # Newell normal for projection plane selection.
    nx = ny = nz = 0.0
    m = len(poly)
    for i in range(m):
        p0, p1 = poly[i], poly[(i + 1) % m]
        nx += (p0[1] - p1[1]) * (p0[2] + p1[2])
        ny += (p0[2] - p1[2]) * (p0[0] + p1[0])
        nz += (p0[0] - p1[0]) * (p0[1] + p1[1])
    anx, any_, anz = abs(nx), abs(ny), abs(nz)
    if anz >= anx and anz >= any_:
        p2d = poly[:, :2]
    elif anx >= any_:
        p2d = poly[:, [1, 2]]
    else:
        p2d = poly[:, [0, 2]]

    area = 0.0
    for i in range(m):
        j = (i + 1) % m
        area += float(p2d[i, 0] * p2d[j, 1] - p2d[j, 0] * p2d[i, 1])
    sign = 1.0 if area >= 0.0 else -1.0

    def cross2(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any], c: np.ndarray[Any, Any]) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * sign

    def inside_tri(
        p: np.ndarray[Any, Any], a: np.ndarray[Any, Any], b: np.ndarray[Any, Any], c: np.ndarray[Any, Any]
    ) -> bool:
        return cross2(a, b, p) >= -1e-12 and cross2(b, c, p) >= -1e-12 and cross2(c, a, p) >= -1e-12

    order = list(range(m))
    tris: list[int] = []
    guard = m * m
    while len(order) > 3 and guard > 0:
        guard -= 1
        clipped = False
        n = len(order)
        for i in range(n):
            i_prev = order[(i - 1) % n]
            i_curr = order[i]
            i_next = order[(i + 1) % n]
            a, b, c = p2d[i_prev], p2d[i_curr], p2d[i_next]
            if cross2(a, b, c) <= 1e-12:
                continue
            if any(inside_tri(p2d[k], a, b, c) for k in order if k not in {i_prev, i_curr, i_next}):
                continue
            tris.extend((int(face_indices[i_prev]), int(face_indices[i_curr]), int(face_indices[i_next])))
            order.pop(i)
            clipped = True
            break
        if not clipped:
            break
    if len(order) == 3:
        tris.extend((int(face_indices[order[0]]), int(face_indices[order[1]]), int(face_indices[order[2]])))
    elif not tris:
        v0 = int(face_indices[0])
        for k in range(1, m - 1):
            tris.extend((v0, int(face_indices[k]), int(face_indices[k + 1])))
    return tris


def _triangulate_face_corners(
    counts: Sequence[int],
    indices: Sequence[int],
    pts: np.ndarray[Any, Any],
    flip_winding: bool,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    tris: list[tuple[int, int, int]] = []
    face_ids: list[int] = []
    pos = 0
    for fi, count in enumerate(counts):
        if count == 3 and pos + 3 <= len(indices):
            tris.append((pos, pos + 2, pos + 1) if flip_winding else (pos, pos + 1, pos + 2))
            face_ids.append(fi)
        elif count >= 4 and pos + count <= len(indices):
            face_verts = [int(indices[pos + k]) for k in range(count)]
            clipped = _ear_clip_polygon(list(range(count)), pts[face_verts])
            for k in range(0, len(clipped), 3):
                a, b, c = pos + clipped[k], pos + clipped[k + 1], pos + clipped[k + 2]
                tris.append((a, c, b) if flip_winding else (a, b, c))
                face_ids.append(fi)
        pos += count
    return tris, face_ids


def usd_to_glb(
    usd_path: str | Path,
    *,
    target_frame: CoordinateFrame | None = None,
    include_textures: bool = True,
    skip_guide_proxy: bool = True,
    embed_physics: bool = True,
    ground_center: bool = False,
) -> ConvertedGlb:
    """Read an OpenUSD stage (incl. `instanceable=true`, `UsdGeom.Subset`, and textures) and emit GLB + bindings."""
    from strata_python.model3d.builder import _quat_align_x

    Usd, UsdGeom, UsdPhysics, UsdShade, UsdSemantics, _Sdf, Gf = _pxr()
    out_frame = CoordinateFrame() if target_frame is None else target_frame
    stage = _open_stage(usd_path)

    src_up: Literal["Y", "Z"] = "Z" if str(UsdGeom.GetStageUpAxis(stage)) == "Z" else "Y"
    src_frame = CoordinateFrame(
        up_axis=src_up,
        handedness="right",
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
    )
    xform_cache = UsdGeom.XformCache()

    binary = bytearray()
    buffer_views: list[Json] = []
    accessors: list[Json] = []
    images: list[Json] = []
    textures: list[Json] = []
    samplers: list[Json] = []
    materials: list[Json] = []
    mat_info_by_key: dict[str, Json] = {}
    mat_index_by_key: dict[str, int] = {}
    image_idx_by_path: dict[Path, tuple[int, str]] = {}
    sampler_idx_by_wrap: dict[int, int] = {}
    tex_idx_by_key: dict[tuple[int, int], int] = {}
    uses_webp = False
    meshes: list[Json] = []
    nodes: list[Json] = []
    pending_meshes: list[Json] = []
    raw_joints: list[Json] = []
    instances: list[InstanceBinding] = []
    binding_by_path: dict[str, int] = {}
    joints: list[JointSpec] = []
    all_mat_semantics: dict[str, list[str]] = {}
    physics_materials: list[PhysicsMaterialSpec] = []
    seen_pmat_paths: set[str] = set()
    physics_bodies: list[PhysicsBodySpec] = []
    collision_api_paths: set[str] = set()
    filtered_collision_pairs: list[tuple[str, str]] = []
    has_articulation_root = False
    basis = _frame_basis_matrix(src_frame, out_frame)
    scale_len = src_frame.meters_per_unit / out_frame.meters_per_unit

    def push_bytes(raw: bytes, target: int | None = None) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        view_idx = len(buffer_views)
        view: Json = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        binary.extend(raw)
        return view_idx

    def push_array(arr: np.ndarray[Any, Any], component_type: int, acc_type: str, target: int) -> int:
        view_idx = push_bytes(arr.tobytes(), target)
        acc: Json = {
            "bufferView": view_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if acc_type == "VEC3" and arr.shape[0] > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    def embed_texture(path: Path, wrap_repeat: bool) -> int:
        nonlocal uses_webp
        if path not in image_idx_by_path:
            raw = path.read_bytes()
            mime = _image_mime(raw)
            view_idx = push_bytes(raw)
            img_idx = len(images)
            images.append({"bufferView": view_idx, "mimeType": mime, "name": path.stem})
            image_idx_by_path[path] = (img_idx, mime)
        img_idx, mime = image_idx_by_path[path]
        wrap = gltf.REPEAT if wrap_repeat else gltf.CLAMP
        if wrap not in sampler_idx_by_wrap:
            sampler_idx_by_wrap[wrap] = len(samplers)
            samplers.append({"wrapS": wrap, "wrapT": wrap})
        samp_idx = sampler_idx_by_wrap[wrap]
        key = (img_idx, samp_idx)
        if key not in tex_idx_by_key:
            tex: Json = {"sampler": samp_idx}
            if mime == "image/webp":
                tex["extensions"] = {"EXT_texture_webp": {"source": img_idx}}
                uses_webp = True
            else:
                tex["source"] = img_idx
            tex_idx_by_key[key] = len(textures)
            textures.append(tex)
        return tex_idx_by_key[key]

    def get_material_info(mat: Any, colour: Any = None) -> Json:
        info = _extract_material_info(mat, UsdShade, UsdSemantics)
        if colour is not None and info["key"] == "__default__":
            info = _display_colour_info(colour, info)
        mk = str(info["key"])
        if mk not in mat_info_by_key:
            mat_info_by_key[mk] = info
            if info["semantic_tags"] and mk != "__default__":
                all_mat_semantics.setdefault(mk, list(info["semantic_tags"]))
        return mat_info_by_key[mk]

    def ensure_material(info: Json) -> int:
        mk = str(info["key"])
        if mk in mat_index_by_key:
            return mat_index_by_key[mk]
        pbr: Json = {
            "baseColorFactor": list(info["base_color"]),
            "metallicFactor": float(info["metallic"]),
            "roughnessFactor": float(info["roughness"]),
        }
        mat_dict: Json = {"name": str(info["name"]), "pbrMetallicRoughness": pbr}
        if include_textures:
            alb_path: Path | None = info["albedo_path"]
            orm_path: Path | None = info["orm_path"]
            nor_path: Path | None = info["normal_path"]
            wrap_repeat = bool(info["wrap_repeat"])
            if alb_path is not None:
                pbr["baseColorFactor"] = [1.0, 1.0, 1.0, float(info["base_color"][3])]
                pbr["baseColorTexture"] = {"index": embed_texture(alb_path, wrap_repeat)}
            if orm_path is not None:
                pbr["metallicFactor"] = 1.0
                pbr["roughnessFactor"] = 1.0
                pbr["metallicRoughnessTexture"] = {"index": embed_texture(orm_path, wrap_repeat)}
            if nor_path is not None:
                mat_dict["normalTexture"] = {"index": embed_texture(nor_path, wrap_repeat)}
        if info["alpha_mode"] == "BLEND":
            mat_dict["alphaMode"] = "BLEND"
        mat_index_by_key[mk] = len(materials)
        materials.append(mat_dict)
        return mat_index_by_key[mk]

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        prim_path = str(prim.GetPath())
        labels = _read_labels(prim, UsdSemantics)
        if "material" in labels:
            all_mat_semantics[prim_path] = labels["material"]

        inst_attr = prim.GetAttribute("strata:instanceId")
        inst_id = str(inst_attr.Get()) if inst_attr and inst_attr.HasValue() else None
        concept_list = labels.get("strata") or labels.get("wikidata_class") or labels.get("wikidata_qcode")
        concept_id = concept_list[0] if concept_list else None

        if inst_id is not None or concept_id is not None or prim.IsInstance():
            binding_by_path[prim_path] = len(instances)
            instances.append(
                InstanceBinding(
                    instance_id=inst_id,
                    concept_id=concept_id,
                    prim_path=prim_path,
                    material_semantics=labels.get("material", []),
                )
            )

        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            has_articulation_root = True

        if prim.HasAPI(UsdPhysics.MaterialAPI) and prim_path not in seen_pmat_paths:
            seen_pmat_paths.add(prim_path)
            pm = UsdPhysics.MaterialAPI(prim)
            physics_materials.append(
                PhysicsMaterialSpec(
                    path=prim_path,
                    name=prim.GetName(),
                    static_friction=_finite_float(pm.GetStaticFrictionAttr().Get()),
                    dynamic_friction=_finite_float(pm.GetDynamicFrictionAttr().Get()),
                    restitution=_finite_float(pm.GetRestitutionAttr().Get()),
                    density=_positive_finite_float(pm.GetDensityAttr().Get()),
                )
            )

        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            fp_rel = prim.GetRelationship("physics:filteredPairs")
            if fp_rel:
                for target in fp_rel.GetTargets():
                    filtered_collision_pairs.append((prim_path, str(target)))

        has_rb = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        has_mass = prim.HasAPI(UsdPhysics.MassAPI)
        has_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        if has_col:
            collision_api_paths.add(prim_path)
        if has_rb or has_mass or has_col:
            rb_en_attr = prim.GetAttribute("physics:rigidBodyEnabled")
            rigid_body = has_rb and not (rb_en_attr and rb_en_attr.HasValue() and rb_en_attr.Get() is False)
            kin_attr = prim.GetAttribute("physics:kinematicEnabled")
            kinematic = bool(kin_attr and kin_attr.HasValue() and kin_attr.Get())
            col_en_attr = prim.GetAttribute("physics:collisionEnabled")
            col_enabled = has_col and not (col_en_attr and col_en_attr.HasValue() and col_en_attr.Get() is False)
            approx_attr_b = prim.GetAttribute("physics:approximation")
            col_approx = str(approx_attr_b.Get()) if approx_attr_b and approx_attr_b.HasValue() else None
            mass_attr = prim.GetAttribute("physics:mass")
            mass_val = _positive_finite_float(mass_attr.Get()) if mass_attr and mass_attr.HasValue() else None
            dens_attr = prim.GetAttribute("physics:density")
            dens_val = _positive_finite_float(dens_attr.Get()) if dens_attr and dens_attr.HasValue() else None
            com_attr = prim.GetAttribute("physics:centerOfMass")
            com_val: Vec3 | None = None
            if com_attr and com_attr.HasValue() and com_attr.Get() is not None:
                c = com_attr.Get()
                com_val = from_canonical_pos(
                    to_canonical_pos((float(c[0]), float(c[1]), float(c[2])), src_frame), out_frame
                )
            inertia_attr = prim.GetAttribute("physics:diagonalInertia")
            inertia_val: Vec3 | None = None
            if inertia_attr and inertia_attr.HasValue() and inertia_attr.Get() is not None:
                di = inertia_attr.Get()
                vec_i = np.abs(basis) @ np.array([float(di[0]), float(di[1]), float(di[2])], dtype=np.float64)
                inertia_val = (
                    float(vec_i[0]) * scale_len * scale_len,
                    float(vec_i[1]) * scale_len * scale_len,
                    float(vec_i[2]) * scale_len * scale_len,
                )
            pmat_path: str | None = None
            bound_pm = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")[0]
            if bound_pm and bound_pm.GetPrim():
                pmat_path = str(bound_pm.GetPrim().GetPath())
            else:
                pm_rel = prim.GetRelationship("material:binding:physics")
                pm_targets = [str(t) for t in pm_rel.GetTargets()] if pm_rel else []
                if pm_targets:
                    pmat_path = pm_targets[0]
            physics_bodies.append(
                PhysicsBodySpec(
                    prim_path=prim_path,
                    name=prim.GetName(),
                    rigid_body=rigid_body,
                    kinematic=kinematic,
                    collision_enabled=col_enabled,
                    collision_approximation=col_approx,
                    mass=mass_val,
                    density=dens_val,
                    center_of_mass=com_val,
                    diagonal_inertia=inertia_val,
                    physics_material=pmat_path,
                )
            )

        if prim.IsA(UsdPhysics.PrismaticJoint) or prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.FixedJoint):
            is_prismatic = prim.IsA(UsdPhysics.PrismaticJoint)
            is_revolute = prim.IsA(UsdPhysics.RevoluteJoint)
            kind: Literal["prismatic", "revolute", "fixed"] = (
                "prismatic" if is_prismatic else "revolute" if is_revolute else "fixed"
            )
            joint_base = UsdPhysics.Joint(prim)
            out_axis: Vec3 | None = None
            lo: float | None = None
            hi: float | None = None
            drive: JointDriveSpec | None = None
            axis_token: str | None = None
            if is_prismatic or is_revolute:
                joint_obj = UsdPhysics.PrismaticJoint(prim) if is_prismatic else UsdPhysics.RevoluteJoint(prim)
                axis_token = str(joint_obj.GetAxisAttr().Get() or "X")
                out_axis = from_canonical_axis(to_canonical_axis(_axis_token_vec(axis_token), src_frame), out_frame)
                lo_attr = joint_obj.GetLowerLimitAttr()
                hi_attr = joint_obj.GetUpperLimitAttr()
                lo = _finite_float(lo_attr.Get()) if lo_attr and lo_attr.HasAuthoredValue() else None
                hi = _finite_float(hi_attr.Get()) if hi_attr and hi_attr.HasAuthoredValue() else None
                if is_prismatic:
                    if lo is not None:
                        lo *= scale_len
                    if hi is not None:
                        hi *= scale_len
                drive = _extract_joint_drive(prim, is_prismatic, scale_len)
            en_attr = joint_base.GetJointEnabledAttr()
            joint_enabled = not (en_attr and en_attr.HasValue() and en_attr.Get() is False)
            lp0_raw = joint_base.GetLocalPos0Attr().Get()
            lp1_raw = joint_base.GetLocalPos1Attr().Get()
            lr0_raw = joint_base.GetLocalRot0Attr().Get()
            lr1_raw = joint_base.GetLocalRot1Attr().Get()
            lp0 = (
                from_canonical_pos(
                    to_canonical_pos((float(lp0_raw[0]), float(lp0_raw[1]), float(lp0_raw[2])), src_frame), out_frame
                )
                if lp0_raw is not None
                else None
            )
            lp1 = (
                from_canonical_pos(
                    to_canonical_pos((float(lp1_raw[0]), float(lp1_raw[1]), float(lp1_raw[2])), src_frame), out_frame
                )
                if lp1_raw is not None
                else None
            )
            lr0 = _convert_usd_quat(lr0_raw, basis) if lr0_raw is not None else None
            lr1 = _convert_usd_quat(lr1_raw, basis) if lr1_raw is not None else None
            jcol_attr = joint_base.GetCollisionEnabledAttr()
            jcol = bool(jcol_attr and jcol_attr.HasValue() and jcol_attr.Get())
            b0 = [str(p) for p in joint_base.GetBody0Rel().GetTargets()]
            b1 = [str(p) for p in joint_base.GetBody1Rel().GetTargets()]
            joints.append(
                JointSpec(
                    joint_id=prim.GetName(),
                    path=prim_path,
                    kind=kind,
                    axis=out_axis,
                    lower_limit=lo,
                    upper_limit=hi,
                    local_pos0=lp0,
                    local_pos1=lp1,
                    local_rot0=lr0,
                    local_rot1=lr1,
                    drive=drive,
                    collision_enabled=jcol,
                    body0=b0[0] if b0 else None,
                    body1=b1[0] if b1 else None,
                )
            )
            raw_joints.append(
                {
                    "joint_id": prim.GetName(),
                    "kind": kind,
                    "axis_token": axis_token,
                    "lo": lo,
                    "hi": hi,
                    "body0": b0[0] if b0 else None,
                    "body1": b1[0] if b1 else None,
                    "lp0_raw": lp0_raw,
                    "lp1_raw": lp1_raw,
                    "lr0_raw": lr0_raw,
                    "lr1_raw": lr1_raw,
                    "enabled": joint_enabled,
                }
            )
            continue

        is_mesh = prim.IsA(UsdGeom.Mesh)
        if not is_mesh and not prim.IsA(UsdGeom.Cube):
            continue
        usd_mesh = UsdGeom.Mesh(prim)
        gprim = UsdGeom.Gprim(prim)
        if skip_guide_proxy:
            purpose = str(UsdGeom.Imageable(prim).ComputePurpose())  # its own, or the one of what it is in
            if purpose in {"guide", "proxy"}:
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
        if is_mesh:
            pts_attr = usd_mesh.GetPointsAttr().Get()
            counts_attr = usd_mesh.GetFaceVertexCountsAttr().Get()
            indices_attr = usd_mesh.GetFaceVertexIndicesAttr().Get()
        else:
            edge = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
            pts_attr = [Gf.Vec3d(*(edge * c for c in corner)) for corner in _BOX_CORNERS]
            counts_attr = [4] * 6
            indices_attr = [i for side in _BOX_SIDES for i in side]
        if not pts_attr or not counts_attr or not indices_attr:
            continue

        face_counts = np.asarray(counts_attr, dtype=np.int64)
        face_vi = np.asarray(indices_attr, dtype=np.int64)
        world_xform = xform_cache.GetLocalToWorldTransform(prim)
        lin3 = np.array([[world_xform[r][c] for c in range(3)] for r in range(3)], dtype=np.float64).T
        converted_pts: list[Vec3] = []
        for p in pts_attr:
            wp = world_xform.Transform(p)
            canon = to_canonical_pos((float(wp[0]), float(wp[1]), float(wp[2])), src_frame)
            converted_pts.append(from_canonical_pos(canon, out_frame))
        pts_arr = np.asarray(converted_pts, dtype=np.float32)

        # A box is always seen from outside: which way its author wound it says nothing about points it does not have.
        is_left_mesh = is_mesh and str(gprim.GetOrientationAttr().Get() or UsdGeom.Tokens.rightHanded) == "leftHanded"
        flip_winding = (
            is_left_mesh ^ (float(world_xform.GetDeterminant()) < 0.0) ^ (src_frame.handedness != out_frame.handedness)
        )
        tri_corners, tri_face_ids = _triangulate_face_corners(
            face_counts.tolist(), face_vi.tolist(), pts_arr, flip_winding
        )
        if not tri_corners:
            continue
        tri_corners_arr = np.asarray(tri_corners, dtype=np.int64)

        approx_attr = prim.GetAttribute("physics:approximation")
        is_sdf_drawer = "drawer" in prim_path.lower() and bool(approx_attr) and str(approx_attr.Get()) == "sdf"

        nrm_val = usd_mesh.GetNormalsAttr().Get() if is_mesh else _BOX_NORMALS
        corner_nrm: np.ndarray[Any, Any] | None = None
        if nrm_val is not None and len(nrm_val) > 0:
            raw_nrm = _read_face_corner_array(
                nrm_val,
                None,
                str(usd_mesh.GetNormalsInterpolation()) if is_mesh else "uniform",
                face_vi,
                face_counts,
                3,
            )
            out_nrms: list[Vec3] = []
            for n in raw_nrm:
                wn = _transform_normal((float(n[0]), float(n[1]), float(n[2])), lin3)
                cn = to_canonical_axis(wn, src_frame)
                out_nrms.append(from_canonical_axis(cn, out_frame))
            corner_nrm = np.asarray(out_nrms, dtype=np.float32)

        corner_uv_raw: np.ndarray[Any, Any] | None = None
        pv_api = UsdGeom.PrimvarsAPI(prim)
        for uv_name in ("st", "st0", "UVMap", "uv"):
            cand = pv_api.FindPrimvarWithInheritance(uv_name)
            if cand and cand.HasValue():
                st_vals = cand.Get()
                st_idxs = cand.GetIndices() if cand.IsIndexed() else None
                corner_uv_raw = _read_face_corner_array(
                    st_vals, st_idxs, str(cand.GetInterpolation()), face_vi, face_counts, 2
                )
                break

        # Its own or the one it inherits, through its palette; used when it is one for all of it.
        colours = pv_api.FindPrimvarWithInheritance("displayColor").ComputeFlattened()
        painted = colours[0] if colours is not None and len(colours) == 1 else None
        mesh_mat_info = get_material_info(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0], painted)
        if (
            not is_mesh
            and corner_uv_raw is None
            and any(mesh_mat_info[f"{m}_path"] for m in ("albedo", "orm", "normal"))
        ):
            corner_uv_raw = np.array(_BOX_SIDE_UVS * 6, dtype=np.float32)  # the whole picture on each side
        n_faces = len(face_counts)
        face_mat_keys = [str(mesh_mat_info["key"])] * n_faces
        for subset in UsdGeom.Subset.GetAllGeomSubsets(usd_mesh) if is_mesh else ():
            if str(subset.GetElementTypeAttr().Get() or "") != "face":
                continue
            s_idx = subset.GetIndicesAttr().Get()
            if not s_idx:
                continue
            s_mat = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            if not s_mat:
                continue
            s_info = get_material_info(s_mat)
            s_key = str(s_info["key"])
            for fi in s_idx:
                if 0 <= int(fi) < n_faces:
                    face_mat_keys[int(fi)] = s_key

        pending_meshes.append(
            {
                "name": prim.GetName(),
                "prim_path": prim_path,
                "pts_arr": pts_arr,
                "tri_corners_arr": tri_corners_arr,
                "tri_face_ids": tri_face_ids,
                "face_vi": face_vi,
                "corner_nrm": corner_nrm,
                "corner_uv_raw": corner_uv_raw,
                "face_mat_keys": face_mat_keys,
                "is_sdf_drawer": is_sdf_drawer,
                "inst_id": inst_id,
                "concept_id": concept_id,
            }
        )

    shift = np.zeros(3, dtype=np.float64)
    if ground_center and pending_meshes:
        all_lo = np.min([m["pts_arr"].min(axis=0) for m in pending_meshes], axis=0).astype(np.float64)
        all_hi = np.max([m["pts_arr"].max(axis=0) for m in pending_meshes], axis=0).astype(np.float64)
        shift = np.array([-(all_lo[0] + all_hi[0]) * 0.5, -all_lo[1], -(all_lo[2] + all_hi[2]) * 0.5], dtype=np.float64)

    rb_specs_by_path: dict[str, PhysicsBodySpec] = (
        {b.prim_path: b for b in physics_bodies if b.rigid_body} if embed_physics else {}
    )
    bodies_by_path: dict[str, PhysicsBodySpec] = {b.prim_path: b for b in physics_bodies}
    pmat_by_path: dict[str, PhysicsMaterialSpec] = {pm.path: pm for pm in physics_materials}

    def nearest_rb(path: str) -> str | None:
        cur = path
        while cur and cur != "/":
            if cur in rb_specs_by_path:
                return cur
            cur = cur.rsplit("/", 1)[0]
        return None

    descendants_by_prefix: dict[str, list[PhysicsBodySpec]] = defaultdict(list)
    if embed_physics:
        for b in physics_bodies:
            parts = b.prim_path.split("/")
            for depth in range(2, len(parts)):
                descendants_by_prefix["/".join(parts[:depth])].append(b)

    def has_authored_collision(path: str) -> bool:
        return path in collision_api_paths or any(
            d.prim_path in collision_api_paths for d in descendants_by_prefix.get(path, ())
        )

    def mesh_has_collision(mesh_path: str, owner_rb: str | None) -> bool:
        if mesh_path in collision_api_paths:
            own = bodies_by_path.get(mesh_path)
            return bool(own is not None and own.collision_enabled)
        desc_cols = [d for d in descendants_by_prefix.get(mesh_path, ()) if d.prim_path in collision_api_paths]
        if desc_cols:
            return any(d.collision_enabled for d in desc_cols)
        if owner_rb is not None and owner_rb in collision_api_paths:
            return rb_specs_by_path[owner_rb].collision_enabled
        return False

    def mesh_pmat_spec(mesh_path: str, owner_rb: str | None) -> PhysicsMaterialSpec | None:
        own = bodies_by_path.get(mesh_path)
        if own is not None and own.physics_material and own.physics_material in pmat_by_path:
            return pmat_by_path[own.physics_material]
        for d in sorted(descendants_by_prefix.get(mesh_path, ()), key=lambda x: x.prim_path):
            if d.physics_material and d.physics_material in pmat_by_path:
                return pmat_by_path[d.physics_material]
        cur = mesh_path.rsplit("/", 1)[0]
        while cur and cur != "/":
            spec = bodies_by_path.get(cur)
            if spec is not None and spec.physics_material and spec.physics_material in pmat_by_path:
                return pmat_by_path[spec.physics_material]
            if owner_rb is not None and cur == owner_rb:
                break
            cur = cur.rsplit("/", 1)[0]
        return None

    def rb_effective_mass(rb_path: str) -> float | None:
        own_mass = rb_specs_by_path[rb_path].mass
        if own_mass is not None:
            return own_mass
        desc = [
            b
            for b in descendants_by_prefix.get(rb_path, ())
            if b.mass is not None and nearest_rb(b.prim_path) == rb_path
        ]
        if not desc:
            return None
        desc_paths = {b.prim_path for b in desc}
        root_vals = [b.mass for b in desc if b.mass is not None and not _has_mass_ancestor(b.prim_path, desc_paths)]
        total = sum(root_vals)
        return total if total > 0.0 else None

    rb_meshes: dict[str, list[Json]] = defaultdict(list)
    rb_origins: dict[str, np.ndarray[Any, Any]] = {}
    root_nodes: list[int] = []
    emitted_physics = False
    khr_pmats: list[Json] = []
    khr_pmat_index: dict[tuple[float, float, float], int] = {}

    def get_khr_pmat(spec: PhysicsMaterialSpec | None) -> int:
        key = _pmat_tuple(spec)
        if key not in khr_pmat_index:
            khr_pmat_index[key] = len(khr_pmats)
            khr_pmats.append({"staticFriction": key[0], "dynamicFriction": key[1], "restitution": key[2]})
        return khr_pmat_index[key]

    def emit_mesh_node(pm_entry: Json, local_origin: np.ndarray[Any, Any]) -> int:
        prim_path: str = pm_entry["prim_path"]
        pts_world = pm_entry["pts_arr"].astype(np.float64) + shift
        if pm_entry["is_sdf_drawer"] and len(pts_world) > 0:
            lo_b = pts_world.min(axis=0)
            hi_b = pts_world.max(axis=0)
            dims = hi_b - lo_b
            drawer_offset: Vec3 = (
                float((lo_b[0] + hi_b[0]) * 0.5),
                float(lo_b[1]),
                float((lo_b[2] + hi_b[2]) * 0.5),
            )
            boxes, vol = hollow_drawer_boxes(
                max(float(dims[0]), 0.05),
                max(float(dims[1]), 0.05),
                max(float(dims[2]), 0.05),
                offset=drawer_offset,
            )
            if prim_path in binding_by_path:
                existing = instances[binding_by_path[prim_path]]
                instances[binding_by_path[prim_path]] = existing.model_copy(
                    update={"usable_volume": vol, "colliders": boxes}
                )
            else:
                binding_by_path[prim_path] = len(instances)
                instances.append(
                    InstanceBinding(
                        instance_id=pm_entry["inst_id"],
                        concept_id=pm_entry["concept_id"] or "urn:strata:concept:drawer",
                        prim_path=prim_path,
                        usable_volume=vol,
                        colliders=boxes,
                    )
                )

        pts_local = (pts_world - local_origin).astype(np.float32)
        by_mat: dict[str, list[int]] = defaultdict(list)
        for ti, fi in enumerate(pm_entry["tri_face_ids"]):
            by_mat[pm_entry["face_mat_keys"][fi]].append(ti)

        tri_corners_arr = pm_entry["tri_corners_arr"]
        face_vi = pm_entry["face_vi"]
        corner_nrm = pm_entry["corner_nrm"]
        corner_uv_raw = pm_entry["corner_uv_raw"]
        mesh_prims: list[Json] = []
        for mk, t_indices in by_mat.items():
            mat_info = mat_info_by_key[mk]
            flat_c = tri_corners_arr[np.asarray(t_indices, dtype=np.int64)].reshape(-1)
            pos_flat = pts_local[face_vi[flat_c]].astype(np.float32)
            parts: list[np.ndarray[Any, Any]] = [pos_flat]
            nrm_flat = corner_nrm[flat_c].astype(np.float32) if corner_nrm is not None else None
            if nrm_flat is not None:
                parts.append(nrm_flat)
            uv_flat: np.ndarray[Any, Any] | None = None
            if corner_uv_raw is not None and include_textures:
                uv_flat = _apply_uv_transform(
                    corner_uv_raw[flat_c], mat_info["uv_scale"], float(mat_info["uv_rot"]), mat_info["uv_trans"]
                )
                parts.append(uv_flat)
            stacked = np.hstack(parts)
            _, first, inv = np.unique(stacked, axis=0, return_index=True, return_inverse=True)
            first_i = first.astype(np.intp)
            prim_attrs: Json = {"POSITION": push_array(pos_flat[first_i], 5126, "VEC3", 34962)}
            if nrm_flat is not None:
                prim_attrs["NORMAL"] = push_array(nrm_flat[first_i], 5126, "VEC3", 34962)
            if uv_flat is not None:
                prim_attrs["TEXCOORD_0"] = push_array(uv_flat[first_i], 5126, "VEC2", 34962)
            idx_flat = inv.reshape(-1).astype(np.uint32)
            idx_acc = push_array(idx_flat.reshape(-1, 1), 5125, "SCALAR", 34963)
            mesh_prims.append({"attributes": prim_attrs, "indices": idx_acc, "material": ensure_material(mat_info)})

        mesh_idx = len(meshes)
        meshes.append({"name": pm_entry["name"], "primitives": mesh_prims})
        node_idx = len(nodes)
        nodes.append({"name": pm_entry["name"], "mesh": mesh_idx})
        return node_idx

    for pm_entry in pending_meshes:
        owner = nearest_rb(pm_entry["prim_path"]) if rb_specs_by_path else None
        if owner is not None:
            rb_meshes[owner].append(pm_entry)
        else:
            n_idx = emit_mesh_node(pm_entry, np.zeros(3, dtype=np.float64))
            if embed_physics and mesh_has_collision(pm_entry["prim_path"], None):
                pmat_idx = get_khr_pmat(mesh_pmat_spec(pm_entry["prim_path"], None))
                nodes[n_idx]["extensions"] = {
                    _PHYSICS_EXT: {
                        "collider": {"geometry": {"node": n_idx, "convexHull": True}, "physicsMaterial": pmat_idx}
                    }
                }
                emitted_physics = True
            root_nodes.append(n_idx)

    rb_node_idx: dict[str, int] = {}
    used_rb_names: set[str] = set()
    physics_joints: list[Json] = []
    if rb_meshes:
        emitted_physics = True
        for rb_path, entries in rb_meshes.items():
            rb_spec = rb_specs_by_path[rb_path]
            rb_prim = stage.GetPrimAtPath(rb_path)
            m_rb = xform_cache.GetLocalToWorldTransform(rb_prim)
            orig_src = m_rb.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
            rb_origin = (
                np.array(
                    from_canonical_pos(
                        to_canonical_pos((float(orig_src[0]), float(orig_src[1]), float(orig_src[2])), src_frame),
                        out_frame,
                    ),
                    dtype=np.float64,
                )
                + shift
            )
            rb_origins[rb_path] = rb_origin

            # Deduplicate RB node names so Havok / ScenePlayer body maps never collide on shared child mesh names.
            base_name = rb_spec.name or "body"
            rb_name = base_name
            suffix = 2
            while rb_name in used_rb_names:
                rb_name = f"{base_name}_{suffix}"
                suffix += 1
            used_rb_names.add(rb_name)

            child_indices: list[int] = []
            any_collider = False
            for pm_entry in entries:
                n_idx = emit_mesh_node(pm_entry, rb_origin)
                child_indices.append(n_idx)
                if mesh_has_collision(pm_entry["prim_path"], rb_path):
                    pmat_idx = get_khr_pmat(mesh_pmat_spec(pm_entry["prim_path"], rb_path))
                    nodes[n_idx]["extensions"] = {
                        _PHYSICS_EXT: {
                            "collider": {"geometry": {"node": n_idx, "convexHull": True}, "physicsMaterial": pmat_idx}
                        }
                    }
                    any_collider = True
            if not any_collider and not has_authored_collision(rb_path):
                for n_idx, pm_entry in zip(child_indices, entries, strict=True):
                    pmat_idx = get_khr_pmat(mesh_pmat_spec(pm_entry["prim_path"], rb_path))
                    nodes[n_idx]["extensions"] = {
                        _PHYSICS_EXT: {
                            "collider": {"geometry": {"node": n_idx, "convexHull": True}, "physicsMaterial": pmat_idx}
                        }
                    }

            motion: Json = {}
            eff_mass = rb_effective_mass(rb_path)
            if eff_mass is not None and eff_mass > 0.0:
                motion["mass"] = _round_num(eff_mass)
            if rb_spec.kinematic:
                motion["isKinematic"] = True

            rb_node: Json = {
                "name": rb_name,
                "children": child_indices,
                "extensions": {_PHYSICS_EXT: {"motion": motion}},
            }
            if any(abs(float(v)) > 1e-9 for v in rb_origin):
                rb_node["translation"] = [_round_num(float(v)) for v in rb_origin]
            idx = len(nodes)
            nodes.append(rb_node)
            rb_node_idx[rb_path] = idx
            root_nodes.append(idx)

        def joint_end_frame(
            body_path: str | None,
            lp_raw: Any,
            lr_raw: Any,
            kind: Literal["prismatic", "revolute", "fixed"],
            axis_token: str | None,
        ) -> tuple[np.ndarray[Any, Any], list[float]] | None:
            if body_path is not None:
                b_prim = stage.GetPrimAtPath(body_path)
                if not b_prim or not b_prim.IsValid():
                    return None
                mat = xform_cache.GetLocalToWorldTransform(b_prim)
                p_local = (
                    Gf.Vec3d(float(lp_raw[0]), float(lp_raw[1]), float(lp_raw[2]))
                    if lp_raw is not None
                    else Gf.Vec3d(0.0, 0.0, 0.0)
                )
                p_src = mat.Transform(p_local)
            else:
                mat = None
                p_src = (
                    Gf.Vec3d(float(lp_raw[0]), float(lp_raw[1]), float(lp_raw[2]))
                    if lp_raw is not None
                    else Gf.Vec3d(0.0, 0.0, 0.0)
                )
            pivot_world = (
                np.array(
                    from_canonical_pos(
                        to_canonical_pos((float(p_src[0]), float(p_src[1]), float(p_src[2])), src_frame),
                        out_frame,
                    ),
                    dtype=np.float64,
                )
                + shift
            )
            if kind == "fixed":
                axis_world: Vec3 = (1.0, 0.0, 0.0)
            else:
                ax_local = _axis_token_vec(str(axis_token or "X"))
                dir_local = (
                    Gf.Quatd(lr_raw).Transform(Gf.Vec3d(*ax_local)) if lr_raw is not None else Gf.Vec3d(*ax_local)
                )
                dir_src = mat.TransformDir(dir_local) if mat is not None else dir_local
                ax_out = from_canonical_axis(
                    to_canonical_axis((float(dir_src[0]), float(dir_src[1]), float(dir_src[2])), src_frame), out_frame
                )
                mag = math.sqrt(ax_out[0] * ax_out[0] + ax_out[1] * ax_out[1] + ax_out[2] * ax_out[2])
                axis_world = (ax_out[0] / mag, ax_out[1] / mag, ax_out[2] / mag) if mag > 1e-9 else (1.0, 0.0, 0.0)
            return pivot_world, [_round_num(v) for v in _quat_align_x(axis_world)]

        def ensure_world_anchor_parent(joint_id: str) -> tuple[int, np.ndarray[Any, Any]]:
            idx = len(nodes)
            nodes.append({"name": f"{joint_id}-world", "children": []})
            root_nodes.append(idx)
            return idx, np.zeros(3, dtype=np.float64)

        for rj in raw_joints:
            if not rj["enabled"]:
                continue
            b0_path: str | None = rj["body0"]
            b1_path: str | None = rj["body1"]
            if not b0_path and not b1_path:
                continue
            rb0 = nearest_rb(b0_path) if b0_path else None
            rb1 = nearest_rb(b1_path) if b1_path else None
            if rb0 is None and rb1 is None:
                continue
            if rb0 is not None and rb0 == rb1:
                continue
            if (b0_path and rb0 not in rb_node_idx) or (b1_path and rb1 not in rb_node_idx):
                continue
            frame0 = joint_end_frame(b0_path, rj["lp0_raw"], rj["lr0_raw"], rj["kind"], rj["axis_token"])
            frame1 = joint_end_frame(b1_path, rj["lp1_raw"], rj["lr1_raw"], rj["kind"], rj["axis_token"])
            if frame0 is None or frame1 is None:
                continue
            pivot0_world, q0_align = frame0
            pivot1_world, q1_align = frame1

            if rb0 is not None:
                parent_node_idx = rb_node_idx[rb0]
                parent_origin = rb_origins[rb0]
            else:
                parent_node_idx, parent_origin = ensure_world_anchor_parent(str(rj["joint_id"]))

            if rb1 is not None:
                child_node_idx = rb_node_idx[rb1]
                child_origin = rb_origins[rb1]
            else:
                child_node_idx, child_origin = ensure_world_anchor_parent(str(rj["joint_id"]))

            off1 = pivot1_world - child_origin
            off0 = pivot0_world - parent_origin

            child_anchor: Json = {"name": f"{rj['joint_id']}-child", "rotation": q1_align}
            if any(abs(float(v)) > 1e-9 for v in off1):
                child_anchor["translation"] = [_round_num(float(v)) for v in off1]
            child_anchor_idx = len(nodes)
            nodes.append(child_anchor)
            nodes[child_node_idx]["children"].append(child_anchor_idx)

            j_def_idx = len(physics_joints)
            physics_joints.append({"limits": _joint_khr_limits(rj["kind"], rj["lo"], rj["hi"])})
            parent_anchor: Json = {
                "name": str(rj["joint_id"]),
                "rotation": q0_align,
                "extensions": {_PHYSICS_EXT: {"joint": {"connectedNode": child_anchor_idx, "joint": j_def_idx}}},
            }
            if any(abs(float(v)) > 1e-9 for v in off0):
                parent_anchor["translation"] = [_round_num(float(v)) for v in off0]
            parent_anchor_idx = len(nodes)
            nodes.append(parent_anchor)
            nodes[parent_node_idx]["children"].append(parent_anchor_idx)

    doc: Json = {
        "asset": {"version": "2.0", "generator": "strata-python.model3d.usd"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
    }
    if images:
        doc["images"] = images
    if textures:
        doc["textures"] = textures
    if samplers:
        doc["samplers"] = samplers
    if emitted_physics:
        khr_ext: Json = {
            "physicsMaterials": khr_pmats or [{"staticFriction": 0.6, "dynamicFriction": 0.5, "restitution": 0.2}]
        }
        if physics_joints:
            khr_ext["physicsJoints"] = physics_joints
        doc["extensions"] = {_PHYSICS_EXT: khr_ext}
    ext_used: list[str] = []
    if uses_webp:
        ext_used.append("EXT_texture_webp")
        doc["extensionsRequired"] = ["EXT_texture_webp"]
    if emitted_physics:
        ext_used.append(_PHYSICS_EXT)
    if ext_used:
        doc["extensionsUsed"] = ext_used
    if binary:
        doc["buffers"] = [{"byteLength": len(binary)}]
    out_glb = gltf.join_glb(doc, bytes(binary))
    return ConvertedGlb(
        glb=out_glb,
        bindings=UsdBindings(
            frame=out_frame,
            instances=instances,
            joints=joints,
            material_semantics=all_mat_semantics,
            physics_materials=physics_materials,
            physics_bodies=physics_bodies,
            filtered_collision_pairs=filtered_collision_pairs,
            physics=_summarize_physics(physics_bodies, physics_materials, joints, has_articulation_root),
        ),
    )


@dataclass(frozen=True, slots=True)
class HeroIngestResult:
    """Output of `ingest_usd_hero`: normalized, simplified GLB paired with extraction & reduction reports."""

    glb: bytes
    bindings: UsdBindings
    normalization: NormalizationReport
    simplification: SimplifyReport


def find_simready_root_usd(asset_dir: str | Path) -> Path:
    """Locate the primary `sm_*.usd*` (or fallback `*.usd*`) stage inside a SimReady asset directory."""
    base = Path(asset_dir).resolve()
    usd_dir = base / "simready_usd"
    search_dir = usd_dir if usd_dir.is_dir() else base
    cands = sorted(p for p in search_dir.glob("sm_*.usd*") if p.is_file())
    if not cands:
        cands = sorted(p for p in search_dir.glob("*.usd*") if p.is_file())
    if not cands:
        raise ValueError(f"No root USD file found under {search_dir}.")
    return cands[0].resolve()


def ingest_usd_hero(
    usd_path: str | Path,
    *,
    target_frame: CoordinateFrame | None = None,
    error: float = 0.002,
    max_texture_size: int = 2048,
    texture_format: TextureFormat = "webp",
    webp_quality: int = 90,
    max_texture_mb: float | None = 8.0,
    generalize: bool = True,
    run_slim: bool = True,
    embed_physics: bool = True,
    ground_center: bool = True,
) -> HeroIngestResult:
    """Extract an OpenUSD asset, normalize materials/textures to WebP, and simplify to a 0.2% hero GLB.

    Passes extracted semantic tags as `material_labels` (tag-only) rather than `material_hints`, so
    high-variance bespoke textures (labels, book covers, food crusts) are never stripped while uniform
    or tileable materials inherit their semantic tag."""
    from strata_python.model3d import normalize, simplify, slim

    converted = usd_to_glb(
        usd_path,
        target_frame=target_frame,
        embed_physics=embed_physics,
        ground_center=ground_center,
    )
    physical_size_m = max(gltf.Glb(converted.glb).size)
    labels: dict[str, str] = {}
    for mat_key, tags in converted.bindings.material_semantics.items():
        if tags:
            leaf = mat_key.rsplit("/", 1)[-1]
            if leaf:
                labels[leaf] = tags[0]
    norm = normalize.normalize_glb(
        converted.glb,
        generalize=generalize,
        max_texture_size=max_texture_size,
        physical_size_m=physical_size_m,
        max_texture_bytes=int(max_texture_mb * 1_000_000) if max_texture_mb is not None else None,
        material_labels=labels or None,
        texture_format=texture_format,
        webp_quality=webp_quality,
    )
    simp = simplify.simplify_glb(norm.glb, error=error)
    out_glb = slim.slim(simp.glb) if run_slim else simp.glb
    return HeroIngestResult(
        glb=out_glb,
        bindings=converted.bindings,
        normalization=norm.report,
        simplification=simp.report,
    )


class WorldStageBuilding(ApiModel):
    """One building placement entry written into a layered portable OpenUSD master world stage."""

    building_id: str
    instance_id: str
    concept_id: str
    position: Vec3 = (0.0, 0.0, 0.0)
    asset_rel_path: str
    payload_rel_path: str | None = None


class StageSliceManifest(ApiModel):
    """Lightweight slice manifest extracted from an OpenUSD world stage for browser delivery."""

    frame: CoordinateFrame
    building_ids: list[str]
    asset_refs: list[str]
    instances: list[InstanceBinding]


def write_world_stage(
    stage_path: str | Path,
    *,
    buildings: Sequence[WorldStageBuilding],
    frame: CoordinateFrame | None = None,
) -> Path:
    """Write a portable layered OpenUSD master stage atomically with relative refs and unique instance/prim IDs."""
    Usd, UsdGeom, _UsdPhysics, _UsdShade, UsdSemantics, Sdf, Gf = _pxr()
    out_frame = CoordinateFrame() if frame is None else frame
    if out_frame.handedness != "right":
        raise ValueError("OpenUSD stages must be right-handed; convert left-handed coordinates at runtime.")

    seen_inst: set[str] = set()
    seen_prims: set[str] = set()
    for b in buildings:
        if b.instance_id in seen_inst:
            raise ValueError(f"Duplicate instance_id {b.instance_id!r} in world stage.")
        seen_inst.add(b.instance_id)
        bname = _safe_usd_name(b.building_id, "building")
        if bname in seen_prims:
            raise ValueError(f"Colliding USD prim name {bname!r} for building {b.building_id!r}.")
        seen_prims.add(bname)
        if _is_forbidden_asset_path(b.asset_rel_path):
            raise ValueError(f"Asset path must be relative: {b.asset_rel_path!r}.")
        if b.payload_rel_path and _is_forbidden_asset_path(b.payload_rel_path):
            raise ValueError(f"Payload path must be relative: {b.payload_rel_path!r}.")

    out_path = Path(stage_path).resolve()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y if out_frame.up_axis == "Y" else UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, out_frame.meters_per_unit)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    for b in buildings:
        bname = _safe_usd_name(b.building_id, "building")
        xform = UsdGeom.Xform.Define(stage, f"/World/{bname}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*b.position))
        prim = xform.GetPrim()
        # Store unique IDs and concept labels on the placement wrapper OUTSIDE the shared reference.
        prim.CreateAttribute("strata:buildingId", Sdf.ValueTypeNames.String).Set(b.building_id)
        prim.CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(b.instance_id)
        sem = UsdSemantics.LabelsAPI.Apply(prim, "strata")
        sem.CreateLabelsAttr().Set([b.concept_id])
        prim.GetReferences().AddReference(b.asset_rel_path)
        if b.payload_rel_path:
            prim.GetPayloads().AddPayload(b.payload_rel_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(out_path))
    return out_path


def slice_world_stage(stage_path: str | Path, *, building_ids: Sequence[str] | None = None) -> StageSliceManifest:
    """Read an OpenUSD master stage and emit a lightweight slice manifest filtered by original `building_id`."""
    _Usd, UsdGeom, _UsdPhysics, _UsdShade, UsdSemantics, _Sdf, _Gf = _pxr()
    stage = _open_stage(stage_path)
    wanted = set(building_ids) if building_ids is not None else None
    up_axis: Literal["Y", "Z"] = "Z" if str(UsdGeom.GetStageUpAxis(stage)) == "Z" else "Y"
    frame = CoordinateFrame(up_axis=up_axis, meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)))

    kept_ids: list[str] = []
    asset_refs: list[str] = []
    instances: list[InstanceBinding] = []
    world = stage.GetPrimAtPath("/World")
    if world:
        for child in world.GetChildren():
            bldg_attr = child.GetAttribute("strata:buildingId")
            orig_id = str(bldg_attr.Get()) if bldg_attr and bldg_attr.HasValue() else str(child.GetName())
            if wanted is not None and orig_id not in wanted and child.GetName() not in wanted:
                continue
            kept_ids.append(orig_id)
            inst_attr = child.GetAttribute("strata:instanceId")
            labels = _read_labels(child, UsdSemantics)
            instances.append(
                InstanceBinding(
                    instance_id=str(inst_attr.Get()) if inst_attr and inst_attr.HasValue() else None,
                    concept_id=(labels.get("strata") or [None])[0],
                    prim_path=str(child.GetPath()),
                )
            )
            for spec in child.GetPrimStack():
                if spec.hasReferences:
                    for ref in spec.referenceList.GetAddedOrExplicitItems():
                        if ref.assetPath and str(ref.assetPath) not in asset_refs:
                            asset_refs.append(str(ref.assetPath))
                if spec.hasPayloads:
                    for pay in spec.payloadList.GetAddedOrExplicitItems():
                        if pay.assetPath and str(pay.assetPath) not in asset_refs:
                            asset_refs.append(str(pay.assetPath))

    return StageSliceManifest(frame=frame, building_ids=kept_ids, asset_refs=asset_refs, instances=instances)


def pack_minimal_glb_box(
    *,
    width: float = 1.0,
    height: float = 1.0,
    depth: float = 1.0,
    color: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0),
    name: str = "box",
) -> bytes:
    """Helper producing a tiny valid solid GLB box with no external assets (used in tests and placeholders)."""
    hx, hy, hz = width * 0.5, height * 0.5, depth * 0.5
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    indices = np.array(
        [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3],
        dtype=np.uint16,
    )
    vb = verts.tobytes()
    ib = indices.tobytes()
    raw = bytearray(vb)
    raw.extend(b"\0" * (-len(raw) % 4))
    idx_offset = len(raw)
    raw.extend(ib)
    doc: Json = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [
            {
                "name": f"{name}_mat",
                "pbrMetallicRoughness": {"baseColorFactor": list(color), "metallicFactor": 0.1, "roughnessFactor": 0.6},
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 8,
                "type": "VEC3",
                "min": [-hx, -hy, -hz],
                "max": [hx, hy, hz],
            },
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(vb), "target": 34962},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": len(ib), "target": 34963},
        ],
        "buffers": [{"byteLength": len(raw)}],
    }
    return gltf.join_glb(doc, bytes(raw))
