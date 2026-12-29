"""OpenUSD adapters, coordinate transforms, hollow drawer colliders, validation, and stage slicing.

Uses lazy `pxr` imports so `strata-python` keeps working without the optional `usd` extra (`pip install
'strata-python[usd]'`). Handles the real-world quirks observed on `nvidia/simready-assets`:
- `instanceable = true` prototypes are traversed via `Usd.TraverseInstanceProxies()`;
- `.usd`/`.usdz` paths are resolved with `Path(...).resolve()` before opening;
- `Z-up` robotics/CAD stages convert cleanly to Strata's canonical RH `Y-up` metre frame (`+Z` front);
- `approx = sdf` drawer colliders expand into 5-box compound colliders + `UsableVolume` for Havok;
- `validate_stage` rejects leaked absolute asset paths, unresolvable relative refs, and duplicate `strata:instanceId`s."""

# pxr (OpenUSD) ships C++ bindings without full stubs; boundaries are typed cleanly.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingImports=false, reportMissingTypeStubs=false, reportAttributeAccessIssue=false

from __future__ import annotations

import math
import re
import struct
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
    """Rotate/mirror a direction vector from `source` into canonical RH `Y-up`."""
    x, y, z = axis
    if source.handedness == "left":
        x = -x
    if source.up_axis == "Z":
        return (x, z, -y)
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
    """Axis-aligned solid collider box in local RH `Y-up` metres."""

    id: str
    center: Vec3
    size: Vec3


def hollow_drawer_boxes(
    width_m: float, height_m: float, depth_m: float, wall_thickness_m: float = 0.02
) -> tuple[list[ColliderBox], UsableVolume]:
    """Build 5-box compound collider geometry (bottom + 4 walls) and inner `UsableVolume` for a hollow drawer."""
    if min(width_m, height_m, depth_m, wall_thickness_m) <= 0.0:
        raise ValueError("Drawer dimensions and wall_thickness_m must be positive.")
    t = min(wall_thickness_m, min(width_m, depth_m) * 0.25, height_m * 0.4)
    inner_w = width_m - 2.0 * t
    inner_d = depth_m - 2.0 * t
    inner_h = height_m - t
    boxes = [
        ColliderBox(id="bottom", center=(0.0, t * 0.5, 0.0), size=(width_m, t, depth_m)),
        ColliderBox(id="left", center=(-(width_m - t) * 0.5, height_m * 0.5, 0.0), size=(t, height_m, depth_m)),
        ColliderBox(id="right", center=((width_m - t) * 0.5, height_m * 0.5, 0.0), size=(t, height_m, depth_m)),
        ColliderBox(id="back", center=(0.0, height_m * 0.5, -(depth_m - t) * 0.5), size=(inner_w, height_m, t)),
        ColliderBox(id="front", center=(0.0, height_m * 0.5, (depth_m - t) * 0.5), size=(inner_w, height_m, t)),
    ]
    volume = UsableVolume(
        center=(0.0, round(t + inner_h * 0.5, 6), 0.0),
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


def validate_stage(stage_or_path: Any) -> StageValidationReport:
    """Validate portability, unit/axis metadata, relative refs, and unique `strata:instanceId`s."""
    Usd, UsdGeom, _UsdPhysics, _UsdShade, _UsdSemantics, Sdf, _Gf = _pxr()
    stage = _open_stage(stage_or_path) if isinstance(stage_or_path, (str, Path)) else stage_or_path

    issues: list[StageIssue] = []
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    if up_axis not in {"Y", "Z"}:
        issues.append(StageIssue(path="/", code="bad_up_axis", message=f"Unsupported upAxis: {up_axis!r}."))
    if not math.isfinite(mpu) or mpu <= 0.0:
        issues.append(StageIssue(path="/", code="bad_units", message=f"Invalid metersPerUnit: {mpu}."))

    # Inspect layer references/payloads authored on every local layer.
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
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                val = attr.Get()
                if val is not None and str(val.path):
                    owner = None
                    for prop_spec in attr.GetPropertyStack():
                        owner = _layer_dir(prop_spec.layer)
                        if owner is not None:
                            break
                    _check_asset_ref(str(val.path), owner, f"{prim_path}.{attr.GetName()}", issues)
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


def glb_to_usd(
    glb_bytes: bytes,
    usd_path: str | Path,
    *,
    concept_id: str | None = None,
    instance_id: str | None = None,
    material_semantics: Mapping[str, str] | None = None,
    frame: CoordinateFrame | None = None,
) -> Path:
    """Convert a GLB asset into a standalone OpenUSD stage with `UsdPreviewSurface` and `UsdSemantics`."""
    Usd, UsdGeom, _UsdPhysics, UsdShade, UsdSemantics, Sdf, Gf = _pxr()
    out_frame = CoordinateFrame() if frame is None else frame
    out_path = Path(usd_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    doc, binary = gltf.split_glb(glb_bytes)
    stage = Usd.Stage.CreateNew(str(out_path))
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
        bc = pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(bc[0]), float(bc[1]), float(bc[2]))
        )
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(bc[3]))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(pbr.get("metallicFactor", 0.0)))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(pbr.get("roughnessFactor", 0.5)))
        usd_mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        sem_tag = (material_semantics or {}).get(str(mat.get("name") or "")) or (mat.get("extras") or {}).get(
            "strata_material"
        )
        if sem_tag:
            msem = UsdSemantics.LabelsAPI.Apply(usd_mat.GetPrim(), "material")
            msem.CreateLabelsAttr().Set([str(sem_tag)])
        usd_mats.append(usd_mat)

    geom_scope = UsdGeom.Scope.Define(stage, "/RootNode/Geometry")
    for mesh_i, mesh in enumerate(doc.get("meshes", [])):
        for prim_i, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pts_raw = _read_accessor(doc, binary, int(attrs["POSITION"])).astype(np.float64)
            pts = [Gf.Vec3f(*from_canonical_pos((float(p[0]), float(p[1]), float(p[2])), out_frame)) for p in pts_raw]
            if "indices" in prim:
                idx = _read_accessor(doc, binary, int(prim["indices"])).reshape(-1).astype(int)
            else:
                idx = np.arange(len(pts), dtype=int)
            tri_count = len(idx) // 3
            face_indices = idx[: tri_count * 3].tolist()
            mesh_name = _safe_usd_name(str(mesh.get("name") or ""), f"mesh_{mesh_i}")
            usd_mesh = UsdGeom.Mesh.Define(stage, f"{geom_scope.GetPath()}/{mesh_name}_{prim_i}")
            usd_mesh.CreatePointsAttr(pts)
            usd_mesh.CreateFaceVertexCountsAttr([3] * tri_count)
            usd_mesh.CreateFaceVertexIndicesAttr(face_indices)
            if "NORMAL" in attrs:
                nrm_raw = _read_accessor(doc, binary, int(attrs["NORMAL"])).astype(np.float64)
                nrms = [
                    Gf.Vec3f(*from_canonical_pos((float(n[0]), float(n[1]), float(n[2])), out_frame)) for n in nrm_raw
                ]
                usd_mesh.CreateNormalsAttr(nrms)
                usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mat_idx = prim.get("material")
            if mat_idx is not None and 0 <= int(mat_idx) < len(usd_mats):
                UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(usd_mats[int(mat_idx)])

    stage.GetRootLayer().Save()
    return out_path


class JointSpec(ApiModel):
    """Articulated physics joint extracted from an OpenUSD stage into canonical RH `Y-up` metres."""

    joint_id: str
    path: str
    kind: Literal["prismatic", "revolute"]
    axis: Vec3
    lower_limit: float
    upper_limit: float
    body0: str | None = None
    body1: str | None = None


class InstanceBinding(ApiModel):
    """Semantic and physical metadata accompanying a converted OpenUSD instance."""

    instance_id: str | None = None
    concept_id: str | None = None
    prim_path: str
    material_semantics: list[str] = Field(default_factory=list[str])
    usable_volume: UsableVolume | None = None
    colliders: list[ColliderBox] = Field(default_factory=list[ColliderBox])


class UsdBindings(ApiModel):
    """Companion manifest emitted beside GLB bytes by `usd_to_glb`."""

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


def _extract_material_pbr(prim: Any, UsdShade: Any) -> tuple[str, list[float], float, float]:
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return "default", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5
    name = str(mat.GetPrim().GetName())
    surface = mat.GetSurfaceOutput().GetConnectedSource()
    color = [0.8, 0.8, 0.8, 1.0]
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
    return name, color, metallic, roughness


def _triangulate(counts: Sequence[int], indices: Sequence[int]) -> list[int]:
    tris: list[int] = []
    pos = 0
    for count in counts:
        if count >= 3 and pos + count <= len(indices):
            v0 = int(indices[pos])
            for k in range(1, count - 1):
                tris.extend((v0, int(indices[pos + k]), int(indices[pos + k + 1])))
        pos += count
    return tris


def usd_to_glb(usd_path: str | Path, *, target_frame: CoordinateFrame | None = None) -> ConvertedGlb:
    """Read an OpenUSD stage (including `instanceable=true` prototypes) and emit canonical GLB + bindings."""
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
    mat_index_by_name: dict[str, int] = {}
    meshes: list[Json] = []
    nodes: list[Json] = []
    instances: list[InstanceBinding] = []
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
            all_mat_semantics[prim.GetName()] = labels["material"]

        inst_attr = prim.GetAttribute("strata:instanceId")
        inst_id = str(inst_attr.Get()) if inst_attr and inst_attr.HasValue() else None
        concept_list = labels.get("strata") or labels.get("wikidata_class") or labels.get("wikidata_qcode")
        concept_id = concept_list[0] if concept_list else None

        if inst_id is not None or concept_id is not None or prim.IsInstance():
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
                    axis=canon_axis,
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
        converted_pts: list[Vec3] = []
        for p in pts_attr:
            wp = world_xform.Transform(p)
            canon = to_canonical_pos((float(wp[0]), float(wp[1]), float(wp[2])), src_frame)
            converted_pts.append(from_canonical_pos(canon, out_frame))
        pts_arr = np.asarray(converted_pts, dtype=np.float32)
        tris = _triangulate(list(counts_attr), list(indices_attr))
        if not tris:
            continue
        idx_arr = np.asarray(tris, dtype=np.uint32)

        approx_attr = prim.GetAttribute("physics:approximation")
        is_sdf_drawer = "drawer" in prim_path.lower() and approx_attr and str(approx_attr.Get()) == "sdf"
        if is_sdf_drawer and len(pts_arr) > 0:
            lo_b = pts_arr.min(axis=0)
            hi_b = pts_arr.max(axis=0)
            dims = hi_b - lo_b
            boxes, vol = hollow_drawer_boxes(
                max(float(dims[0]), 0.05), max(float(dims[1]), 0.05), max(float(dims[2]), 0.05)
            )
            instances.append(
                InstanceBinding(
                    instance_id=inst_id,
                    concept_id=concept_id or "urn:strata:concept:drawer",
                    prim_path=prim_path,
                    usable_volume=vol,
                    colliders=boxes,
                )
            )

        mat_name, bc, metallic, roughness = _extract_material_pbr(prim, UsdShade)
        if mat_name not in mat_index_by_name:
            mat_index_by_name[mat_name] = len(materials)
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
        pos_acc = push_array(pts_arr, 5126, "VEC3", 34962)
        idx_acc = push_array(idx_arr.reshape(-1, 1), 5125, "SCALAR", 34963)
        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": prim.GetName(),
                "primitives": [
                    {"attributes": {"POSITION": pos_acc}, "indices": idx_acc, "material": mat_index_by_name[mat_name]}
                ],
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
    """Write a portable layered OpenUSD master stage with relative asset refs, payloads, and unique instance IDs."""
    Usd, UsdGeom, _UsdPhysics, _UsdShade, UsdSemantics, Sdf, Gf = _pxr()
    out_frame = CoordinateFrame() if frame is None else frame
    out_path = Path(stage_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y if out_frame.up_axis == "Y" else UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, out_frame.meters_per_unit)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    for b in buildings:
        bname = _safe_usd_name(b.building_id, "building")
        xform = UsdGeom.Xform.Define(stage, f"/World/{bname}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*b.position))
        prim = xform.GetPrim()
        # Store unique strata:instanceId and concept label on the placement wrapper OUTSIDE the shared reference.
        prim.CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(b.instance_id)
        sem = UsdSemantics.LabelsAPI.Apply(prim, "strata")
        sem.CreateLabelsAttr().Set([b.concept_id])
        prim.GetReferences().AddReference(b.asset_rel_path)
        if b.payload_rel_path:
            prim.GetPayloads().AddPayload(b.payload_rel_path)

    stage.GetRootLayer().Save()
    return out_path


def slice_world_stage(stage_path: str | Path, *, building_ids: Sequence[str] | None = None) -> StageSliceManifest:
    """Read an OpenUSD master stage and emit a lightweight slice manifest for selected buildings."""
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
            if wanted is not None and child.GetName() not in wanted:
                continue
            kept_ids.append(child.GetName())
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
    return gltf.join_glb(doc, struct.pack(f"{len(raw)}s", bytes(raw)))
