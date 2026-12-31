"""Unit tests for `strata_python.model3d.health`."""

import io
import math
import struct
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from strata_python.model3d import gltf, health, waste


def _make_glb(
    *,
    points: list[tuple[float, float, float]] | None = None,
    normals: list[tuple[float, float, float]] | None = None,
    uvs: list[tuple[float, float]] | None = None,
    indices: list[int] | None = None,
    two_sided: bool = False,
    moved: int | None = None,
    mode: int = 4,
    extra_doc: dict[str, Any] | None = None,
    images: list[bytes] | None = None,
) -> bytes:
    """Build a small self-contained GLB for health-check tests."""
    pts = points if points is not None else [(-0.5, 0.0, 0.5), (0.5, 0.0, 0.5), (-0.5, 0.0, -0.5)]
    nrms = normals if normals is not None else [(0.0, 1.0, 0.0)] * len(pts)
    idxs = indices if indices is not None else [0, 1, 2]
    binary = bytearray()
    views: list[dict[str, int]] = []
    accessors: list[dict[str, Any]] = []

    def add_acc(data: bytes, kind: str, component: int, count: int) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": count, "type": kind})
        return len(accessors) - 1

    attrs: dict[str, int] = {
        "POSITION": add_acc(b"".join(struct.pack("<3f", *c) for c in pts), "VEC3", 5126, len(pts)),
    }
    if normals is not None or nrms:
        attrs["NORMAL"] = add_acc(b"".join(struct.pack("<3f", *n) for n in nrms), "VEC3", 5126, len(nrms))
    if uvs is not None:
        attrs["TEXCOORD_0"] = add_acc(b"".join(struct.pack("<2f", *u) for u in uvs), "VEC2", 5126, len(uvs))
    idx_acc = add_acc(struct.pack(f"<{len(idxs)}I", *idxs), "SCALAR", 5125, len(idxs))
    primitive: dict[str, Any] = {"attributes": attrs, "indices": idx_acc, "material": 0, "mode": mode}

    img_entries: list[dict[str, Any]] = []
    for raw in images or []:
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)})
        binary.extend(raw)
        img_entries.append({"bufferView": len(views) - 1, "mimeType": "image/png"})

    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "root", "children": [1, 2]}, {"name": "a", "mesh": 0}, {"name": "b", "mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "materials": [{"doubleSided": two_sided}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if img_entries:
        doc["images"] = img_entries
    if moved is not None:
        target: dict[str, Any] = {"path": "rotation"} | ({"node": moved} if moved >= 0 else {})
        doc["animations"] = [{"name": "sway", "channels": [{"target": target}]}]
    if extra_doc:
        doc.update(extra_doc)
    doc["buffers"] = [{"byteLength": len(binary)}]
    return gltf.join_glb(doc, bytes(binary))


def _box_glb(
    *, omit_minus_x: bool = False, flip_normals: bool = False, shift: tuple[float, float, float] = (0.0, 0.5, 0.0)
) -> bytes:
    """Unit cube standing on y=0 by default, optionally dropping -X or flipping normals inward."""
    dx, dy, dz = shift
    pts = [
        (-0.5 + dx, -0.5 + dy, -0.5 + dz),
        (0.5 + dx, -0.5 + dy, -0.5 + dz),
        (0.5 + dx, 0.5 + dy, -0.5 + dz),
        (-0.5 + dx, 0.5 + dy, -0.5 + dz),
        (-0.5 + dx, -0.5 + dy, 0.5 + dz),
        (0.5 + dx, -0.5 + dy, 0.5 + dz),
        (0.5 + dx, 0.5 + dy, 0.5 + dz),
        (-0.5 + dx, 0.5 + dy, 0.5 + dz),
    ]
    sides = [
        ((0, 3, 2, 1), (0.0, 0.0, -1.0)),  # -Z
        ((4, 5, 6, 7), (0.0, 0.0, 1.0)),  # +Z
        ((0, 1, 5, 4), (0.0, -1.0, 0.0)),  # -Y
        ((2, 3, 7, 6), (0.0, 1.0, 0.0)),  # +Y
        ((1, 2, 6, 5), (1.0, 0.0, 0.0)),  # +X
        ((0, 4, 7, 3), (-1.0, 0.0, 0.0)),  # -X
    ]
    pos_b = bytearray()
    nrm_b = bytearray()
    idx_b = bytearray()
    v = 0
    for (a, b, c, d), n in sides:
        if omit_minus_x and n == (-1.0, 0.0, 0.0):
            continue
        out_n = (-n[0], -n[1], -n[2]) if flip_normals else n
        for idx in (a, b, c, d):
            pos_b.extend(struct.pack("<3f", *pts[idx]))
            nrm_b.extend(struct.pack("<3f", *out_n))
        idx_b.extend(struct.pack("<6H", v, v + 1, v + 2, v, v + 2, v + 3))
        v += 4
    binary = bytes(pos_b + nrm_b + idx_b)
    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "box", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": v, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": v, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": len(idx_b) // 2, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
            {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b)},
            {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(idx_b)},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    return gltf.join_glb(doc, binary)


def _png_bytes(size: int, rgba: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (size, size), rgba).save(buf, "PNG")
    return buf.getvalue()


def _found(data: bytes, *, real_size: bool = False) -> list[tuple[str, str]]:
    res = health.check(data, real_size=real_size)
    assert len({f.check for f in res}) == len(res)
    return [(f.check, f.severity) for f in res]


def test_unreadable_and_nonfinite_and_degenerate_geometry() -> None:
    assert _found(b"not a glb") == [("unreadable geometry", "fail")]

    bad_norm = _make_glb(normals=[(math.nan, 1.0, 0.0)] * 3)
    assert ("non-finite geometry", "fail") in _found(bad_norm)

    zero_ext = _make_glb(points=[(0.0, 0.0, 0.0)] * 3, indices=[0, 1, 2])
    assert ("degenerate geometry", "fail") in _found(zero_ext)

    # Mostly zero-area triangles on a non-zero bounding box.
    flat = _make_glb(
        points=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (2.0, 0.0, 0.0)],
        indices=[0, 1, 2, 0, 0, 3, 1, 1, 3],
    )
    assert ("degenerate geometry", "fail") in _found(flat)


def test_inside_out_respects_active_scene_sparse_accessors_and_double_sided() -> None:
    assert _found(_make_glb()) == []
    assert _found(_make_glb(indices=[0, 2, 1])) == [("inside out", "fail")]
    assert _found(_make_glb(indices=[0, 2, 1], two_sided=True)) == []
    lines_glb = _make_glb(indices=[0, 2, 1], mode=1)
    assert health.inside_out(*gltf.split_glb(lines_glb)) == []
    assert _found(lines_glb) == [("unreadable geometry", "fail")]

    # Inactive scene holding an inside-out mesh and a sparse accessor with NORMAL must be ignored cleanly.
    doc, binary = gltf.split_glb(_box_glb())
    doc["accessors"].append({"componentType": 5126, "count": 3, "type": "VEC3", "sparse": {"count": 0}})
    doc["accessors"].append({"componentType": 5123, "count": 3, "type": "SCALAR"})
    bad_pos = len(doc["accessors"]) - 2
    bad_idx = len(doc["accessors"]) - 1
    doc["meshes"].append({"primitives": [{"attributes": {"POSITION": bad_pos, "NORMAL": bad_pos}, "indices": bad_idx}]})
    doc["nodes"].append({"mesh": len(doc["meshes"]) - 1})
    doc["scenes"].append({"nodes": [len(doc["nodes"]) - 1]})
    assert _found(gltf.join_glb(doc, binary)) == []


def test_whole_only_and_bloat_and_coplanar_sheets(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _found(_make_glb(moved=0)) == [("moves as one block", "warn")]
    assert _found(_make_glb(moved=1)) == []
    assert _found(_make_glb(moved=-1)) == []

    box = _box_glb()
    assert _found(box) == []

    monkeypatch.setattr(
        health,
        "_surface_stats",
        lambda doc, binary, model=None: (12_000, 10.0, {"+X": 10.0}, [(1000, 9.996), (11_000, 0.004)]),
    )
    assert _found(box) == [("micro-detail bloat", "fail")]

    monkeypatch.setattr(
        health,
        "_surface_stats",
        lambda doc, binary, model=None: (120_000, 10.0, {"+X": 10.0}, [(120_000, 10.0)]),
    )
    assert _found(box) == [("many triangles", "warn")]

    monkeypatch.setattr(
        health,
        "_surface_stats",
        lambda doc, binary, model=None: (250_000, 10.0, {"+X": 10.0}, [(250_000, 10.0)]),
    )
    assert _found(box) == [("too many triangles", "fail")]
    monkeypatch.undo()

    # 30 back-to-back opposing pairs = 60 faces warns; same-winding duplicates do not.
    def pair_glb(*, opposing: bool, pairs: int) -> bytes:
        pts: list[tuple[float, float, float]] = []
        idxs: list[int] = []
        for i in range(pairs):
            x = float(i)
            pts.extend([(x, 0.0, 0.0), (x + 0.5, 0.0, 0.0), (x, 0.0, -1.0)])
            b = i * 3
            second = [b, b + 2, b + 1] if opposing else [b, b + 1, b + 2]
            idxs.extend([b, b + 1, b + 2, *second])
        return _make_glb(points=pts, indices=idxs)

    assert ("pinched sheets", "warn") in _found(pair_glb(opposing=True, pairs=30))
    assert not any(c == "pinched sheets" for c, _ in _found(pair_glb(opposing=False, pairs=55)))


def test_stray_debris_and_placement_and_draw_calls() -> None:
    # A 1m box plus a tiny detached speck 10m away fails stray debris.
    doc, binary = gltf.split_glb(_box_glb())
    speck = struct.pack("<9f", 10.0, 0.0, 0.0, 10.02, 0.0, 0.0, 10.0, 0.02, 0.0)
    idx_s = struct.pack("<3H", 0, 1, 2)
    off_p = len(binary)
    off_i = off_p + len(speck)
    binary2 = binary + speck + idx_s
    doc["bufferViews"].append({"buffer": 0, "byteOffset": off_p, "byteLength": len(speck)})
    doc["bufferViews"].append({"buffer": 0, "byteOffset": off_i, "byteLength": len(idx_s)})
    doc["accessors"].append(
        {"bufferView": len(doc["bufferViews"]) - 2, "componentType": 5126, "count": 3, "type": "VEC3"}
    )
    doc["accessors"].append(
        {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
    )
    doc["meshes"].append(
        {"primitives": [{"attributes": {"POSITION": len(doc["accessors"]) - 2}, "indices": len(doc["accessors"]) - 1}]}
    )
    doc["nodes"].append({"name": "speck", "mesh": 1})
    doc["scenes"][0]["nodes"].append(1)
    doc["buffers"] = [{"byteLength": len(binary2)}]
    assert ("stray debris", "fail") in _found(gltf.join_glb(doc, binary2))

    # Ground and horizontal pivot thresholds differ between real_size and generic.
    floating = _box_glb(shift=(0.0, 0.65, 0.0))  # min_y = 0.15 on height 1.0
    assert ("off floor", "warn") in _found(floating, real_size=True)
    assert not any(c == "off floor" for c, _ in _found(floating, real_size=False))

    shifted = _box_glb(shift=(2.0, 0.5, 0.0))
    assert ("off centre", "warn") in _found(shifted)

    # Draw-call explosion.
    def many_prims(n: int) -> bytes:
        d, b = gltf.split_glb(_box_glb())
        d["nodes"] = [{"mesh": 0} for _ in range(n)]
        d["scenes"] = [{"nodes": list(range(n))}]
        return gltf.join_glb(d, b)

    assert ("many parts", "warn") in _found(many_prims(101))
    assert ("too many parts", "fail") in _found(many_prims(301))


def test_textures_missing_uv_corrupt_blank_orphan_oversized_and_low_res() -> None:
    good_png = _png_bytes(16, (180, 120, 80, 255))
    clear_png = _png_bytes(16, (180, 120, 80, 0))
    black_png = _png_bytes(16, (0, 0, 0, 255))

    # Missing TEXCOORD_0 on textured primitive.
    no_uv = _make_glb(
        images=[good_png],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        },
    )
    assert ("missing UVs", "fail") in _found(no_uv)

    # Corrupt image bytes.
    corrupt = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[b"not-a-png"],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        },
    )
    assert ("corrupt texture", "fail") in _found(corrupt)

    # Blank (all transparent and all black) albedos.
    for raw in (clear_png, black_png):
        blank = _make_glb(
            uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
            images=[raw],
            extra_doc={
                "textures": [{"source": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            },
        )
        assert ("blank texture", "fail") in _found(blank)

    # Orphan image not referenced by any material.
    orphan = _make_glb(images=[good_png])
    assert ("unused textures", "warn") in _found(orphan)

    # Low-res albedo stretched across >0.5 m when real_size=True.
    low_res = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[good_png],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        },
    )
    assert ("low-res texture", "warn") in _found(low_res, real_size=True)
    assert not any(c == "low-res texture" for c, _ in _found(low_res, real_size=False))

    # Oversized dimension (> 2048 px) warns.
    big_png = _png_bytes(2050, (120, 140, 160, 255))
    big = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[big_png],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        },
    )
    assert ("oversized textures", "warn") in _found(big)


def test_physics_checks_mass_colliders_joints_and_density() -> None:
    def with_physics(
        nodes: list[dict[str, Any]], ext: dict[str, Any], shapes: list[dict[str, Any]] | None = None
    ) -> bytes:
        doc, binary = gltf.split_glb(_box_glb())
        doc["nodes"] = nodes
        doc["scenes"] = [{"nodes": [0]}]
        doc["extensionsUsed"] = ["KHR_physics_rigid_bodies", "KHR_implicit_shapes"]
        doc["extensions"] = {
            "KHR_physics_rigid_bodies": ext,
            "KHR_implicit_shapes": {
                "shapes": shapes if shapes is not None else [{"type": "box", "box": {"size": [1, 1, 1]}}]
            },
        }
        return gltf.join_glb(doc, binary)

    # Healthy dynamic body with collider.
    good = with_physics(
        [
            {
                "name": "body",
                "mesh": 0,
                "children": [1],
                "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 10.0}}},
            },
            {
                "name": "col",
                "extensions": {"KHR_physics_rigid_bodies": {"collider": {"geometry": {"shape": 0}}}},
            },
        ],
        {},
    )
    assert _found(good) == []

    # Joint-constrained dynamic child without its own collider is accepted (e.g. clock hand).
    hinged = with_physics(
        [
            {
                "name": "body",
                "mesh": 0,
                "children": [1, 2],
                "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 10.0}}},
            },
            {"name": "col", "extensions": {"KHR_physics_rigid_bodies": {"collider": {"geometry": {"shape": 0}}}}},
            {
                "name": "hand",
                "children": [3],
                "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 1.0}}},
            },
            {
                "name": "hinge",
                "extensions": {"KHR_physics_rigid_bodies": {"joint": {"connectedNode": 0, "joint": 0}}},
            },
        ],
        {"physicsJoints": [{"limits": [{"min": -1.0, "max": 1.0}]}]},
    )
    assert _found(hinged) == []

    # Unconstrained dynamic body without collider + bad mass + bad collider ref + absurd density.
    bad = with_physics(
        [
            {
                "name": "body",
                "mesh": 0,
                "children": [1, 2],
                "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": -5.0}}},
            },
            {"name": "col", "extensions": {"KHR_physics_rigid_bodies": {"collider": {"geometry": {"shape": 9}}}}},
            {
                "name": "badjoint",
                "translation": [50.0, 0.0, 0.0],
                "extensions": {"KHR_physics_rigid_bodies": {"joint": {"connectedNode": 0, "joint": 0}}},
            },
        ],
        {"physicsJoints": [{"limits": [{"min": 2.0, "max": 1.0}]}]},
    )
    got = _found(bad)
    assert ("broken physics", "fail") in got
    assert ("broken joint", "fail") in got

    no_col = with_physics(
        [{"name": "body", "mesh": 0, "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 10.0}}}}],
        {},
    )
    assert ("missing collider", "fail") in _found(no_col)

    heavy = with_physics(
        [
            {
                "name": "body",
                "mesh": 0,
                "children": [1],
                "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 50_000.0}}},
            },
            {"name": "col", "extensions": {"KHR_physics_rigid_bodies": {"collider": {"geometry": {"shape": 0}}}}},
        ],
        {},
    )
    assert ("absurd physics mass", "fail") in _found(heavy)


def test_check_level_and_render_and_looks_and_wasted(monkeypatch: pytest.MonkeyPatch) -> None:
    full = _box_glb()
    missing_back = _box_glb(omit_minus_x=True)
    flipped = _box_glb(flip_normals=True)

    assert health.check_level(full, full) == []
    assert [(f.check, f.severity) for f in health.check_level(full, missing_back)] == [("broken medium level", "fail")]
    assert [(f.check, f.severity) for f in health.check_level(full, flipped)] == [("medium inside out", "fail")]

    # Tiny scale (1e-7) still buckets cardinal sides accurately.
    t_full_doc, t_full_bin = gltf.split_glb(full)
    t_miss_doc, t_miss_bin = gltf.split_glb(missing_back)
    for d in (t_full_doc, t_miss_doc):
        d["nodes"][0]["scale"] = [4e-7, 1e-7, 1e-7]
    res_tiny = health.check_level(gltf.join_glb(t_full_doc, t_full_bin), gltf.join_glb(t_miss_doc, t_miss_bin))
    assert [(f.check, f.severity) for f in res_tiny] == [("broken medium level", "fail")]
    assert "-X side" in res_tiny[0].message

    # check_render: views look down from above, clean box passes, missing back fails visual LOD diff, blank/black detected.
    assert health.RENDER_VIEWS == (
        ("front", health.still.YAW, health.still.PITCH),
        ("back", (health.still.YAW + 180.0) % 360.0, health.still.PITCH),
        ("side", (health.still.YAW - 90.0) % 360.0, health.still.PITCH),
    )
    assert all(health.still.camera(yaw, pitch)[2][1] < 0 for _, yaw, pitch in health.RENDER_VIEWS)
    assert health.check_render(full, full, size=64) == []
    lod_res = health.check_render(full, missing_back, size=64)
    assert any(f.check == "visual LOD mismatch" and f.severity == "fail" for f in lod_res)

    monkeypatch.setattr(health.still, "draw", lambda *a, **kw: _png_bytes(64, (0, 0, 0, 0)))
    assert [(f.check, f.severity) for f in health.check_render(full, size=64)] == [("blank render", "fail")]
    monkeypatch.setattr(health.still, "draw", lambda *a, **kw: _png_bytes(64, (2, 2, 2, 255)))
    assert [(f.check, f.severity) for f in health.check_render(full, size=64)] == [("flat render", "warn")]
    monkeypatch.undo()

    # check_looks.
    from strata_python.model3d.looks import light as looks_light

    assert health.check_looks(full) == []
    monkeypatch.setattr(
        looks_light,
        "detailed",
        lambda _scene, detail: SimpleNamespace(
            facts={"corners": 300 if detail == "light" else 90},
            data=b"x" * (200 if detail == "light" else 80),
        ),
    )
    assert [(f.check, f.severity) for f in health.check_looks(full)] == [("bloated light preview", "warn")]

    # wasted.
    class Total:
        triangles, spare, empty, doubled, hidden = 100, 60, 3, 0, 10

    monkeypatch.setattr(waste, "audit", lambda _: None)
    monkeypatch.setattr(waste, "total", lambda _: Total())
    assert [f.check for f in health.wasted(b"")] == ["spare triangles", "flat or doubled"]


def test_review_regressions_geometry_textures_physics_animation_and_render() -> None:
    # Unindexed inside-out triangle is detected.
    unidx_doc, unidx_bin = gltf.split_glb(_make_glb(indices=[0, 2, 1]))
    del unidx_doc["meshes"][0]["primitives"][0]["indices"]
    # Swap vertices 1 and 2 in POSITION buffer to remain wound inward without indices.
    raw_pos = bytearray(unidx_bin)
    v1 = bytes(raw_pos[12:24])
    v2 = bytes(raw_pos[24:36])
    raw_pos[12:24], raw_pos[24:36] = v2, v1
    assert ("inside out", "fail") in _found(gltf.join_glb(unidx_doc, bytes(raw_pos)))

    # Non-multiple-of-3 index count reports unreadable geometry instead of ValueError.
    bad_idx = _make_glb(indices=[0, 1, 2, 0])
    assert ("unreadable geometry", "fail") in _found(bad_idx)

    # Normal accessor length mismatch reports unreadable geometry instead of IndexError.
    bad_nrm_doc, bad_nrm_bin = gltf.split_glb(_make_glb())
    bad_nrm_doc["accessors"][bad_nrm_doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]["count"] = 1
    assert ("unreadable geometry", "fail") in _found(gltf.join_glb(bad_nrm_doc, bad_nrm_bin))

    # KHR_texture_transform texCoord=1 overrides outer texCoord=0.
    good_png = _png_bytes(8, (180, 120, 80, 255))
    khr_uv = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[good_png],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {
                            "index": 0,
                            "extensions": {"KHR_texture_transform": {"texCoord": 1}},
                        }
                    }
                }
            ],
        },
    )
    assert ("missing UVs", "fail") in _found(khr_uv)

    # Extension texture slot (clearcoatTexture) marks its image as used, and invalid texture index fails.
    clearcoat = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[good_png],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"extensions": {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 0}}}}],
        },
    )
    assert not any(c == "unused textures" for c, _ in _found(clearcoat))

    bad_tex_ref = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        extra_doc={"materials": [{"normalTexture": {"index": 99}}]},
    )
    assert ("corrupt texture", "fail") in _found(bad_tex_ref)

    # Huge JSON int mass (10**400), parent without collider joined to child without collider,
    # nested child collider not hiding parent's missing collider, and far connectedNode anchor.
    doc, binary = gltf.split_glb(_box_glb())
    doc["extensionsUsed"] = ["KHR_physics_rigid_bodies", "KHR_implicit_shapes"]
    doc["extensions"] = {
        "KHR_physics_rigid_bodies": {"physicsJoints": [{"limits": []}]},
        "KHR_implicit_shapes": {"shapes": [{"type": "box", "box": {"size": [1, 1, 1]}}]},
    }
    doc["nodes"] = [
        {
            "name": "parent",
            "mesh": 0,
            "children": [1],
            "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 10**400}}},
        },
        {
            "name": "child",
            "children": [2],
            "extensions": {"KHR_physics_rigid_bodies": {"motion": {"mass": 1.0}}},
        },
        {
            "name": "joint",
            "extensions": {"KHR_physics_rigid_bodies": {"joint": {"connectedNode": 0, "joint": 0}}},
        },
    ]
    got = _found(gltf.join_glb(doc, binary))
    assert ("broken physics", "fail") in got
    assert ("missing collider", "fail") in got

    doc["nodes"][0]["extensions"]["KHR_physics_rigid_bodies"]["motion"]["mass"] = 5.0
    doc["nodes"].append(
        {"name": "child_col", "extensions": {"KHR_physics_rigid_bodies": {"collider": {"geometry": {"shape": 0}}}}}
    )
    doc["nodes"][1]["children"].append(3)
    assert ("missing collider", "fail") in _found(gltf.join_glb(doc, binary))

    doc["nodes"].append({"name": "far", "translation": [50.0, 0.0, 0.0]})
    doc["scenes"][0]["nodes"].append(4)
    doc["nodes"][2]["extensions"]["KHR_physics_rigid_bodies"]["joint"]["connectedNode"] = 4
    assert ("broken joint", "fail") in _found(gltf.join_glb(doc, binary))

    # Malformed animation dict, inactive mesh in whole_only, and 1,100-node deep hierarchy.
    bad_anim = _make_glb(extra_doc={"animations": [{"name": "broken"}]})
    assert ("malformed animation", "fail") in _found(bad_anim)

    inactive_doc, inactive_bin = gltf.split_glb(_make_glb(moved=0))
    inactive_doc["nodes"].append({"name": "unused", "mesh": 0})
    assert ("moves as one block", "warn") in _found(gltf.join_glb(inactive_doc, inactive_bin))

    deep_doc, deep_bin = gltf.split_glb(_box_glb())
    deep_nodes: list[dict[str, Any]] = [{"children": [i + 1]} for i in range(1100)]
    deep_nodes.append({"mesh": 0})
    deep_doc["nodes"] = deep_nodes
    deep_doc["scenes"] = [{"nodes": [0]}]
    deep_doc["animations"] = [{"name": "move", "channels": [{"target": {"node": 0, "path": "rotation"}}]}]
    assert ("moves as one block", "warn") in _found(gltf.join_glb(deep_doc, deep_bin))

    # check_render catches corrupt image decode failures and translated/scaled LOD framing mismatch.
    corrupt_render = _make_glb(
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
        images=[b"corrupt"],
        extra_doc={
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        },
    )
    assert [(f.check, f.severity) for f in health.check_render(corrupt_render, size=32)] == [
        ("corrupt texture", "fail")
    ]

    full = _box_glb()
    moved = _box_glb(shift=(10.0, 0.5, 0.0))
    assert any(f.check == "visual LOD mismatch" for f in health.check_render(full, moved, size=64))
