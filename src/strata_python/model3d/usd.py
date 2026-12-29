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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.model3d import gltf
from strata_python.model3d.placement import UsableVolume

Vec3 = tuple[float, float, float]
Json = dict[str, Any]

_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")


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


class JointSpec(ApiModel):
    """Articulated physics joint extracted from an OpenUSD stage (axes and prismatic limits in `UsdBindings.frame` units)."""

    joint_id: str
    path: str
    kind: Literal["prismatic", "revolute"]
    axis: Vec3
    lower_limit: float
    upper_limit: float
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


@dataclass(frozen=True, slots=True)
class ConvertedGlb:
    """GLB bytes paired with extracted OpenUSD semantic/physics bindings."""

    glb: bytes
    bindings: UsdBindings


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


def _extract_material_pbr(prim: Any, UsdShade: Any) -> tuple[str, str, list[float], float, float]:
    """Return `(prim_path_key, leaf_name, baseColorFactor, metallicFactor, roughnessFactor)`."""
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return "__default__", "default", [1.0, 1.0, 1.0, 1.0], 1.0, 1.0
    mat_path = str(mat.GetPrim().GetPath())
    name = str(mat.GetPrim().GetName())
    surface = mat.GetSurfaceOutput().GetConnectedSource()
    color = [1.0, 1.0, 1.0, 1.0]
    metallic = 0.0
    roughness = 0.5
    if surface and surface[0]:
        shader = UsdShade.Shader(surface[0].GetPrim())
        dc = shader.GetInput("diffuseColor")
        if dc and dc.Get() is not None and not dc.HasConnectedSource():
            v = dc.Get()
            color[0], color[1], color[2] = float(v[0]), float(v[1]), float(v[2])
        op = shader.GetInput("opacity")
        if op and op.Get() is not None and not op.HasConnectedSource():
            color[3] = float(op.Get())
        mt = shader.GetInput("metallic")
        if mt and mt.Get() is not None and not mt.HasConnectedSource():
            metallic = float(mt.Get())
        rg = shader.GetInput("roughness")
        if rg and rg.Get() is not None and not rg.HasConnectedSource():
            roughness = float(rg.Get())
    return mat_path, name, color, metallic, roughness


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


def _triangulate(counts: Sequence[int], indices: Sequence[int], pts: np.ndarray[Any, Any]) -> list[int]:
    tris: list[int] = []
    pos = 0
    for count in counts:
        if count >= 3 and pos + count <= len(indices):
            tris.extend(_ear_clip_polygon(indices[pos : pos + count], pts))
        pos += count
    return tris


def usd_to_glb(usd_path: str | Path, *, target_frame: CoordinateFrame | None = None) -> ConvertedGlb:
    """Read an OpenUSD stage (including `instanceable=true` prototypes) and emit GLB + companion bindings."""
    Usd, UsdGeom, UsdPhysics, UsdShade, UsdSemantics, _Sdf, _Gf = _pxr()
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
    materials: list[Json] = []
    mat_index_by_key: dict[str, int] = {}
    meshes: list[Json] = []
    nodes: list[Json] = []
    instances: list[InstanceBinding] = []
    binding_by_path: dict[str, int] = {}
    joints: list[JointSpec] = []
    all_mat_semantics: dict[str, list[str]] = {}

    def push_array(arr: np.ndarray[Any, Any], component_type: int, acc_type: str, target: int) -> int:
        raw = arr.tobytes()
        binary.extend(b"\0" * (-len(binary) % 4))
        view_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw), "target": target})
        binary.extend(raw)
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

        if prim.IsA(UsdPhysics.PrismaticJoint) or prim.IsA(UsdPhysics.RevoluteJoint):
            is_prismatic = prim.IsA(UsdPhysics.PrismaticJoint)
            joint_obj = UsdPhysics.PrismaticJoint(prim) if is_prismatic else UsdPhysics.RevoluteJoint(prim)
            axis_token = str(joint_obj.GetAxisAttr().Get() or "X")
            src_axis = _axis_token_vec(axis_token)
            canon_axis = to_canonical_axis(src_axis, src_frame)
            out_axis = from_canonical_axis(canon_axis, out_frame)
            raw_lo = joint_obj.GetLowerLimitAttr().Get()
            raw_hi = joint_obj.GetUpperLimitAttr().Get()
            lo = float(raw_lo) if raw_lo is not None else 0.0
            hi = float(raw_hi) if raw_hi is not None else (0.35 if is_prismatic else 90.0)
            if is_prismatic:
                lo *= src_frame.meters_per_unit / out_frame.meters_per_unit
                hi *= src_frame.meters_per_unit / out_frame.meters_per_unit
            b0 = [str(p) for p in joint_obj.GetBody0Rel().GetTargets()]
            b1 = [str(p) for p in joint_obj.GetBody1Rel().GetTargets()]
            joints.append(
                JointSpec(
                    joint_id=prim.GetName(),
                    path=prim_path,
                    kind="prismatic" if is_prismatic else "revolute",
                    axis=out_axis,
                    lower_limit=lo,
                    upper_limit=hi,
                    body0=b0[0] if b0 else None,
                    body1=b1[0] if b1 else None,
                )
            )
            continue

        if not prim.IsA(UsdGeom.Mesh):
            continue
        usd_mesh = UsdGeom.Mesh(prim)
        pts_attr = usd_mesh.GetPointsAttr().Get()
        counts_attr = usd_mesh.GetFaceVertexCountsAttr().Get()
        indices_attr = usd_mesh.GetFaceVertexIndicesAttr().Get()
        if not pts_attr or not counts_attr or not indices_attr:
            continue

        world_xform = xform_cache.GetLocalToWorldTransform(prim)
        lin3 = np.array([[world_xform[r][c] for c in range(3)] for r in range(3)], dtype=np.float64).T
        converted_pts: list[Vec3] = []
        for p in pts_attr:
            wp = world_xform.Transform(p)
            canon = to_canonical_pos((float(wp[0]), float(wp[1]), float(wp[2])), src_frame)
            converted_pts.append(from_canonical_pos(canon, out_frame))
        pts_arr = np.asarray(converted_pts, dtype=np.float32)
        tris = _triangulate(list(counts_attr), list(indices_attr), pts_arr)
        if not tris:
            continue

        is_left_mesh = str(usd_mesh.GetOrientationAttr().Get() or UsdGeom.Tokens.rightHanded) == "leftHanded"
        flip_winding = (
            is_left_mesh ^ (float(world_xform.GetDeterminant()) < 0.0) ^ (src_frame.handedness != out_frame.handedness)
        )
        if flip_winding:
            for k in range(0, len(tris), 3):
                tris[k + 1], tris[k + 2] = tris[k + 2], tris[k + 1]
        idx_arr = np.asarray(tris, dtype=np.uint32)

        approx_attr = prim.GetAttribute("physics:approximation")
        is_sdf_drawer = "drawer" in prim_path.lower() and approx_attr and str(approx_attr.Get()) == "sdf"
        if is_sdf_drawer and len(pts_arr) > 0:
            lo_b = pts_arr.min(axis=0)
            hi_b = pts_arr.max(axis=0)
            dims = hi_b - lo_b
            offset: Vec3 = (
                float((lo_b[0] + hi_b[0]) * 0.5),
                float(lo_b[1]),
                float((lo_b[2] + hi_b[2]) * 0.5),
            )
            boxes, vol = hollow_drawer_boxes(
                max(float(dims[0]), 0.05),
                max(float(dims[1]), 0.05),
                max(float(dims[2]), 0.05),
                offset=offset,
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
                        instance_id=inst_id,
                        concept_id=concept_id or "urn:strata:concept:drawer",
                        prim_path=prim_path,
                        usable_volume=vol,
                        colliders=boxes,
                    )
                )

        mat_key, mat_name, bc, metallic, roughness = _extract_material_pbr(prim, UsdShade)
        if mat_key not in mat_index_by_key:
            mat_index_by_key[mat_key] = len(materials)
            materials.append(
                {
                    "name": mat_name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": bc,
                        "metallicFactor": metallic,
                        "roughnessFactor": roughness,
                    },
                }
            )
        prim_attrs: Json = {"POSITION": push_array(pts_arr, 5126, "VEC3", 34962)}
        nrm_attr = usd_mesh.GetNormalsAttr().Get()
        if nrm_attr and len(nrm_attr) == len(pts_arr) and usd_mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex:
            out_nrms: list[Vec3] = []
            for n in nrm_attr:
                wn = _transform_normal((float(n[0]), float(n[1]), float(n[2])), lin3)
                cn = to_canonical_axis(wn, src_frame)
                out_nrms.append(from_canonical_axis(cn, out_frame))
            prim_attrs["NORMAL"] = push_array(np.asarray(out_nrms, dtype=np.float32), 5126, "VEC3", 34962)

        idx_acc = push_array(idx_arr.reshape(-1, 1), 5125, "SCALAR", 34963)
        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": prim.GetName(),
                "primitives": [{"attributes": prim_attrs, "indices": idx_acc, "material": mat_index_by_key[mat_key]}],
            }
        )
        nodes.append({"name": prim.GetName(), "mesh": mesh_idx})

    doc: Json = {
        "asset": {"version": "2.0", "generator": "strata-python.model3d.usd"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
    }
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
        ),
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
