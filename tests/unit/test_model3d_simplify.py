"""Unit tests for the bundled MIT meshoptimizer wrapper and `simplify_glb`."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from PIL import Image

from strata_python.model3d import _meshopt, gltf, simplify, still


def _sphere_mesh(segments: int = 32, rings: int = 24, radius: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts: list[list[float]] = []
    uvs: list[list[float]] = []
    for j in range(rings + 1):
        phi = math.pi * j / rings
        v = j / rings
        for i in range(segments + 1):
            theta = 2.0 * math.pi * i / segments
            u = i / segments
            pts.append(
                [
                    radius * math.sin(phi) * math.cos(theta),
                    radius * math.cos(phi),
                    radius * math.sin(phi) * math.sin(theta),
                ]
            )
            uvs.append([u, v])
    faces: list[list[int]] = []
    stride = segments + 1
    for j in range(rings):
        for i in range(segments):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            if j > 0:
                faces.append([a, b, c])
            if j < rings - 1:
                faces.append([b, d, c])
    return np.asarray(pts, np.float32), np.asarray(faces, np.uint32), np.asarray(uvs, np.float32)


def _webp_bytes(arr: np.ndarray, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="WEBP", quality=82)
    return buf.getvalue()


def _make_glb(
    positions: np.ndarray,
    faces: np.ndarray,
    *,
    uvs: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    with_webp: bool = False,
    with_normals: bool = True,
    with_animation: bool = False,
    with_skin: bool = False,
    mode: int = 4,
) -> bytes:
    out = bytearray()
    views: list[dict[str, object]] = []
    accessors: list[dict[str, object]] = []

    def add(arr: np.ndarray, kind: str, component: int, extra: dict[str, object] | None = None) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        raw = arr.tobytes()
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)})
        out.extend(raw)
        a: dict[str, object] = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(arr),
            "type": kind,
        }
        if extra:
            a.update(extra)
        accessors.append(a)
        return len(accessors) - 1

    attrs: dict[str, int] = {
        "POSITION": add(
            positions.astype(np.float32),
            "VEC3",
            5126,
            {"min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
        )
    }
    if with_normals:
        nrms = positions / np.maximum(np.linalg.norm(positions, axis=1, keepdims=True), 1e-6)
        attrs["NORMAL"] = add(nrms.astype(np.float32), "VEC3", 5126)
    if uvs is not None:
        attrs["TEXCOORD_0"] = add(uvs.astype(np.float32), "VEC2", 5126)
    if colors is not None:
        attrs["COLOR_0"] = add(colors.astype(np.float32), "VEC3", 5126)
    if with_skin:
        joints = np.zeros((len(positions), 4), dtype=np.uint8)
        weights = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(positions), 1))
        attrs["JOINTS_0"] = add(joints, "VEC4", 5121)
        attrs["WEIGHTS_0"] = add(weights, "VEC4", 5126)

    prim: dict[str, object] = {"attributes": attrs, "mode": mode}
    if mode == 4:
        prim["indices"] = add(faces.reshape(-1).astype(np.uint32), "SCALAR", 5125)

    doc: dict[str, object] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "part", "mesh": 0}],
        "meshes": [{"name": "m", "primitives": [prim]}],
        "accessors": accessors,
        "bufferViews": views,
    }
    if with_webp:
        img_raw = _webp_bytes(np.full((16, 16, 3), [180, 90, 60], dtype=np.uint8))
        out.extend(b"\0" * (-len(out) % 4))
        iv = len(views)
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(img_raw)})
        out.extend(img_raw)
        doc["images"] = [{"bufferView": iv, "mimeType": "image/webp", "name": "tex"}]
        doc["textures"] = [{"extensions": {"EXT_texture_webp": {"source": 0}}}]
        doc["materials"] = [
            {"name": "mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}
        ]
        doc["extensionsUsed"] = ["EXT_texture_webp"]
        doc["extensionsRequired"] = ["EXT_texture_webp"]
    if with_animation:
        times = add(np.array([0.0, 1.0], dtype=np.float32), "SCALAR", 5126, {"min": [0.0], "max": [1.0]})
        rots = add(np.array([[0, 0, 0, 1], [0, 1, 0, 0]], dtype=np.float32), "VEC4", 5126)
        doc["animations"] = [
            {
                "name": "spin",
                "samplers": [{"input": times, "output": rots}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
            }
        ]
    if with_skin:
        ibm = add(np.eye(4, dtype=np.float32).reshape(1, 16), "MAT4", 5126)
        nodes = doc["nodes"]
        assert isinstance(nodes, list)
        nodes.append({"name": "root"})
        nodes[0]["skin"] = 0
        doc["scenes"] = [{"nodes": [0, 1]}]
        doc["skins"] = [{"joints": [1], "inverseBindMatrices": ibm}]
    doc["buffers"] = [{"byteLength": len(out)}]
    return gltf.join_glb(doc, bytes(out))


def test_meshopt_low_level_and_no_heap_leak() -> None:
    pts, faces, uvs = _sphere_mesh(24, 16)
    flat = faces.reshape(-1)
    assert _meshopt.simplify_scale(pts) > 0.0
    assert _meshopt.simplify_scale(np.zeros((0, 3), dtype=np.float32)) == 0.0
    assert _meshopt.simplify(np.zeros(0, dtype=np.uint32), pts, 0, 0.01)[0].size == 0
    assert (
        _meshopt.simplify_with_attributes(np.zeros(0, dtype=np.uint32), pts, uvs, np.array([0.5, 0.5]), 0, 0.01)[0].size
        == 0
    )

    with pytest.raises(ValueError, match="Expected attributes shape"):
        _meshopt.simplify_with_attributes(flat, pts, uvs[:2], np.array([0.5, 0.5]), 0, 0.01)
    with pytest.raises(ValueError, match="1 to 32"):
        _meshopt.simplify_with_attributes(
            flat, pts, np.zeros((len(pts), 0), np.float32), np.zeros(0, np.float32), 0, 0.01
        )

    base_heap = _meshopt.heap_used()
    for _ in range(50):
        out_i, err = _meshopt.simplify(flat, pts, 0, 0.01, options=_meshopt.LOCK_BORDER)
        assert len(out_i) < len(flat)
        assert err >= 0.0
    assert _meshopt.heap_used() == base_heap

    out_abs, _ = _meshopt.simplify(flat, pts, 0, 0.005, options=_meshopt.ERROR_ABSOLUTE)
    assert len(out_abs) < len(flat)


def test_simplify_glb_plain_open_textured_colored_and_animated() -> None:
    pts, faces, uvs = _sphere_mesh(32, 24)

    # Plain closed sphere shrinks significantly at 0.2% error and keeps valid still render.
    plain = _make_glb(pts, faces, with_animation=True)
    res = simplify.simplify_glb(plain, error=0.002)
    assert res.report.triangles_after < res.report.triangles_before
    assert res.report.bytes_after < res.report.bytes_before
    assert gltf.Glb(res.glb).clips == [("spin", 1.0)]
    assert still.draw(gltf.Glb(res.glb), 64)[:4] == b"\x89PNG"

    # Open mesh (missing triangles) still simplifies cleanly.
    open_glb = _make_glb(pts, faces[:-10])
    open_res = simplify.simplify_glb(open_glb, error=0.005)
    assert open_res.report.triangles_after < open_res.report.triangles_before

    # Textured WebP mesh preserves EXT_texture_webp, UVs, and tiled UV spans.
    tiled_uv = uvs * 4.0
    tex_glb = _make_glb(pts, faces, uvs=tiled_uv, with_webp=True)
    tex_res = simplify.simplify_glb(tex_glb, error=0.005)
    tex_doc, _ = gltf.split_glb(tex_res.glb)
    assert tex_res.report.triangles_after < tex_res.report.triangles_before
    assert "EXT_texture_webp" in tex_doc["extensionsRequired"]
    assert "TEXCOORD_0" in tex_doc["meshes"][0]["primitives"][0]["attributes"]
    assert still.draw(gltf.Glb(tex_res.glb), 64)[:4] == b"\x89PNG"

    # Vertex-colored mesh preserves COLOR_0 values.
    colors = (np.abs(pts) > 0.25).astype(np.float32)
    col_glb = _make_glb(pts, faces, colors=colors)
    col_res = simplify.simplify_glb(col_glb, error=0.005, recompute_normals=False)
    col_surf = gltf.Glb(col_res.glb).surfaces[0]
    assert col_surf.colours is not None
    assert col_surf.normals is not None

    # Skinned mesh & non-triangle primitive pass through verbatim without breaking.
    small_faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.uint32)
    skin_glb = _make_glb(pts[:6], small_faces, with_skin=True)
    skin_res = simplify.simplify_glb(skin_glb, error=0.01)
    assert skin_res.report.triangles_after == skin_res.report.triangles_before
    assert gltf.Glb(skin_res.glb).held()[0].bones.shape[0] == 6

    line_glb = _make_glb(pts[:6], small_faces, mode=1)
    line_doc, line_bin = gltf.split_glb(line_glb)
    # Add a triangle primitive so Glb validation passes (Glb requires at least one triangle).
    line_doc["meshes"][0]["primitives"].append(
        {"attributes": {"POSITION": 0}, "indices": len(line_doc["accessors"]), "mode": 4}
    )
    line_bin = line_bin + b"\0" * (-len(line_bin) % 4)
    idx_raw = np.array([0, 1, 2], dtype=np.uint32).tobytes()
    line_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(line_bin), "byteLength": len(idx_raw)})
    line_doc["accessors"].append(
        {"bufferView": len(line_doc["bufferViews"]) - 1, "componentType": 5125, "count": 3, "type": "SCALAR"}
    )
    line_bin += idx_raw
    line_doc["buffers"] = [{"byteLength": len(line_bin)}]
    mixed = gltf.join_glb(line_doc, line_bin)
    mixed_res = simplify.simplify_glb(mixed, error=0.01)
    assert mixed_res.report.triangles_after >= 1


def test_simplify_validation_and_empty_fallbacks() -> None:
    pts, faces, _ = _sphere_mesh(12, 8)
    glb = _make_glb(pts, faces)
    with pytest.raises(ValueError, match="non-negative"):
        simplify.simplify_glb(glb, error=-0.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        simplify.simplify_glb(glb, ratio=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        simplify.simplify_primitive(pts, faces, error=-1.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        simplify.simplify_primitive(pts, faces, ratio=-0.5)

    # Degenerate face set returns None with allow_drop=True, original with allow_drop=False.
    deg_faces = np.array([[0, 0, 1]], dtype=np.uint32)
    assert simplify.simplify_primitive(pts, deg_faces, allow_drop=True) is None
    kept = simplify.simplify_primitive(pts, deg_faces, allow_drop=False)
    assert kept is not None
    assert len(kept.faces) == 1

    # Huge error collapses everything: allow_drop=True -> None, allow_drop=False -> original.
    assert (
        simplify.simplify_primitive(pts, faces, error=100.0, absolute_error=True, prune=True, allow_drop=True) is None
    )
    unsimplified = simplify.simplify_primitive(
        pts, faces, error=100.0, absolute_error=True, prune=True, allow_drop=False
    )
    assert unsimplified is not None
    assert len(unsimplified.faces) == len(faces)

    # Empty strided accessor returns shape (0, width) instead of negative-count ValueError.
    empty_doc = {
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 0, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 0, "byteStride": 32}],
    }
    empty_arr = simplify.read_accessor(empty_doc, b"", 0)
    assert empty_arr.shape == (0, 3)
    assert empty_arr.dtype == np.dtype("<f4")

    with pytest.raises(ValueError, match="between 0 and 1"):
        simplify.simplify_glb(glb, min_area_ratio=1.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        simplify.simplify_primitive(pts, faces, min_area_ratio=-0.1)


def _double_sided_panel_grid(nx: int = 12, ny: int = 12, thickness: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a subdivided two-sided sheet (front +Z and back -Z) optionally sharing exact positions."""
    pts: list[list[float]] = []
    faces: list[list[int]] = []
    for side in (0, 1):
        z = thickness * 0.5 if side == 0 else -thickness * 0.5
        base = len(pts)
        for j in range(ny + 1):
            for i in range(nx + 1):
                pts.append([i / nx - 0.5, j / ny - 0.5, z])
        stride = nx + 1
        for j in range(ny):
            for i in range(nx):
                a = base + j * stride + i
                b = a + 1
                c = a + stride
                d = c + 1
                if side == 0:
                    faces.extend([[a, b, c], [b, d, c]])
                else:
                    faces.extend([[a, c, b], [b, c, d]])
    return np.asarray(pts, np.float32), np.asarray(faces, np.uint32)


def test_weld_separates_opposing_sheets_and_preserves_area() -> None:
    pts, faces = _double_sided_panel_grid(12, 12, thickness=0.0)
    wpos, wfaces, _, _, _ = simplify.weld_attributes(pts, faces)
    # Every vertex position is shared by front (+Z) and back (-Z), so opposing sheets must stay separate.
    assert len(wpos) == 2 * 13 * 13
    assert len(wfaces) == len(faces)
    before = simplify._surface_area(pts, faces)
    res = simplify.simplify_primitive(pts, faces, error=0.02, absolute_error=True, min_area_ratio=0.95)
    assert res is not None
    assert simplify._surface_area(res.positions, res.faces) >= before * 0.95


def test_weld_smooth_fan_consistent_above_128_corners() -> None:
    # Identical open fans whose normals span ~116 deg stay unsplit at both <=128 and >128 corners.
    for n in (128, 130):
        pts: list[list[float]] = [[0.0, 0.5, 0.0]]
        for i in range(n + 1):
            ang = math.radians(116.0 * i / n - 58.0)
            pts.append([math.cos(ang), 0.0, math.sin(ang)])
        faces = np.asarray([[0, 1 + i, 2 + i] for i in range(n)], np.uint32)
        pos = np.asarray(pts, np.float32)
        wpos, wfaces, _, _, _ = simplify.weld_attributes(pos, faces)
        assert len(wpos) == len(pos)
        assert len(wfaces) == n


def test_weld_unequal_tessellation_and_cluster_compatibility() -> None:
    # 64 front-facing (+Z) and 4 back-facing (-Z) triangles share the center vertex (0, 0, 0): must split into 2.
    pts: list[list[float]] = [[0.0, 0.0, 0.0]]
    faces: list[list[int]] = []
    for side, n in ((0, 64), (1, 4)):
        ring_start = len(pts)
        for i in range(n):
            a = 2.0 * math.pi * i / n
            pts.append([math.cos(a), math.sin(a), 0.0])
        for i in range(n):
            j = ring_start + (i + 1) % n
            k = ring_start + i
            faces.append([0, k, j] if side == 0 else [0, j, k])
    wpos, wfaces, _, _, _ = simplify.weld_attributes(np.asarray(pts, np.float32), np.asarray(faces, np.uint32))
    centers = np.flatnonzero(np.linalg.norm(wpos, axis=1) < 1e-6)
    assert len(centers) == 2
    assert len(wfaces) == 68

    # Normals +Z, -Y, +Y, -Z sharing one edge: checking all cluster members keeps opposing normals apart.
    e_pts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0]],
        np.float32,
    )
    e_faces = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4], [0, 5, 1]], np.uint32)
    ewpos, ewfaces, _, _, _ = simplify.weld_attributes(e_pts, e_faces)
    corners = ewpos[ewfaces].astype(np.float64)
    fn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    for vid in range(len(ewpos)):
        inc = fn[np.any(ewfaces == vid, axis=1)]
        if len(inc) > 1:
            assert float((inc @ inc.T).min()) >= -0.5


def test_simplify_glb_anisotropic_scale_matches_baked_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    # A unit box scaled [100, 0.01, 0.01] has placed area ~4.0002 (NOT 60,000), so an unscaled area-1 panel
    # beside it holds ~20% share and keeps min_area_ratio=0.95 whether scaled by node transform or baked in.
    box_pts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        np.float32,
    )
    box_faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        np.uint32,
    )
    panel_pts = np.array([[0, 0, 2], [1, 0, 2], [1, 1, 2], [0, 1, 2]], np.float32)
    panel_faces = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)

    def build_two_mesh(scaled_node: bool) -> bytes:
        bp = box_pts if scaled_node else (box_pts * np.array([100.0, 0.01, 0.01], np.float32))
        raw = bytearray()
        views: list[dict[str, object]] = []
        accs: list[dict[str, object]] = []

        def add(arr: np.ndarray, kind: str, comp: int) -> int:
            raw.extend(b"\0" * (-len(raw) % 4))
            views.append({"buffer": 0, "byteOffset": len(raw), "byteLength": arr.nbytes})
            raw.extend(arr.tobytes())
            a: dict[str, object] = {
                "bufferView": len(views) - 1,
                "componentType": comp,
                "count": len(arr),
                "type": kind,
            }
            if kind == "VEC3":
                a["min"] = arr.min(axis=0).tolist()
                a["max"] = arr.max(axis=0).tolist()
            accs.append(a)
            return len(accs) - 1

        b_node: dict[str, object] = {"mesh": 0}
        if scaled_node:
            b_node["scale"] = [100.0, 0.01, 0.01]
        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [b_node, {"mesh": 1}],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": add(bp, "VEC3", 5126)},
                            "indices": add(box_faces.reshape(-1), "SCALAR", 5125),
                        }
                    ]
                },
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": add(panel_pts, "VEC3", 5126)},
                            "indices": add(panel_faces.reshape(-1), "SCALAR", 5125),
                        }
                    ]
                },
            ],
            "accessors": accs,
            "bufferViews": views,
            "buffers": [{"byteLength": len(raw)}],
        }
        return gltf.join_glb(doc, bytes(raw))

    seen_guards: list[tuple[float | None, np.ndarray | None]] = []
    real_sp = simplify.simplify_primitive

    def spy(*args: object, **kwargs: object) -> object:
        seen_guards.append((kwargs.get("min_area_ratio"), kwargs.get("area_transform")))  # type: ignore[arg-type]
        return real_sp(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(simplify, "simplify_primitive", spy)
    simplify.simplify_glb(build_two_mesh(scaled_node=True), error=0.002)
    simplify.simplify_glb(build_two_mesh(scaled_node=False), error=0.002)
    assert [g for g, _ in seen_guards] == [0.95, 0.95, 0.95, 0.95]
    assert seen_guards[0][1] is not None
    np.testing.assert_allclose(np.diag(seen_guards[0][1]), [100.0, 0.01, 0.01])
    assert seen_guards[1][1] is not None
    np.testing.assert_allclose(seen_guards[1][1], np.eye(3))


def test_zero_tri_collapse_retries_halved_error_on_micro_specs() -> None:
    # Build 20 tiny high-poly spheres spread inside a 2m box (analogous to 3mm screws on a 2m locker).
    base_p, base_f, _ = _sphere_mesh(segments=16, rings=12, radius=0.001)
    all_p: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    offset = 0
    for k in range(20):
        x = (k % 5) * 0.25
        y = (k // 5) * 0.5
        all_p.append(base_p + np.array([x, y, 0.0], np.float32))
        all_f.append(base_f + offset)
        offset += len(base_p)
    pos = np.vstack(all_p)
    faces = np.vstack(all_f).astype(np.uint32)
    wpos, wfaces, _, _, _ = simplify.weld_attributes(pos, faces)
    # Verify raw error=0.002 collapses to 0 in meshopt directly, yet simplify_primitive retries and reduces drastically.
    raw_out, _ = _meshopt.simplify(wfaces.reshape(-1), wpos, 0, 0.002)
    assert len(raw_out) == 0
    res = simplify.simplify_primitive(pos, faces, error=0.002, allow_drop=False)
    assert res is not None
    assert 0 < len(res.faces) < len(faces) // 20


def _reference_creased_normals(
    positions: np.ndarray, faces: np.ndarray, crease_cos: float = simplify.CREASE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    corners = positions[faces].astype(np.float64)
    weighted = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    unit = weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-20)
    around: list[list[int]] = [[] for _ in range(len(positions))]
    for f, face in enumerate(faces.tolist()):
        for v in face:
            around[v].append(f)
    made: dict[tuple[int, tuple[int, ...]], int] = {}
    where: list[int] = []
    normals: list[np.ndarray] = []
    out_faces = np.empty_like(faces)
    for f, face in enumerate(faces.tolist()):
        for k, v in enumerate(face):
            near = np.asarray(around[v], dtype=np.intp)
            group = near[unit[near] @ unit[f] >= crease_cos]
            key = (v, tuple(group.tolist()))
            slot = made.get(key, -1)
            if slot < 0:
                slot = len(where)
                made[key] = slot
                n = weighted[group].sum(axis=0) if len(group) else unit[f]
                normals.append(n / max(float(np.linalg.norm(n)), 1e-20))
                where.append(v)
            out_faces[f, k] = slot
    return np.asarray(where, dtype=np.intp), np.asarray(normals, dtype=np.float32), out_faces


def test_creased_normals_matches_reference_smooth_sharp_and_high_valence() -> None:
    # Smooth sphere + sharp box corners + high-valence fan (d=32 > 24).
    sp, sf, _ = _sphere_mesh(16, 12)
    fan_segs = 80  # > 64 so chunked high-valence similarity exercises multiple chunks.
    fan_pts = [[0.0, 0.2, 0.0]] + [
        [math.cos(2 * math.pi * i / fan_segs), 0.35 * (i % 2), math.sin(2 * math.pi * i / fan_segs)]
        for i in range(fan_segs)
    ]
    fan_faces = [[0, 1 + i, 1 + (i + 1) % fan_segs] for i in range(fan_segs)]
    box_pts = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        np.float32,
    )
    box_faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        np.uint32,
    )
    for pos, faces in (
        (sp, sf),
        (np.asarray(fan_pts, np.float32), np.asarray(fan_faces, np.uint32)),
        (box_pts, box_faces),
    ):
        vm_vec, n_vec, f_vec = simplify.creased_normals(pos, faces)
        vm_ref, n_ref, f_ref = _reference_creased_normals(pos, faces)
        assert np.allclose(pos[vm_vec][f_vec], pos[vm_ref][f_ref], atol=1e-6)
        assert np.allclose(n_vec[f_vec], n_ref[f_ref], atol=1e-5)
