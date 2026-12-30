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
