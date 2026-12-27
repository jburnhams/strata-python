import math

import pytest

from strata_python import colours, materials
from strata_python.model3d import gltf, still
from strata_python.model3d.builder import (
    EMISSIVE_STRENGTH_EXT,
    PHYSICS_EXT,
    SHAPES_EXT,
    MaterialSpec,
    MeshBuilder,
    Opening,
    PhysicsJoint,
    SceneBuilder,
)


def test_material_spec_validation_and_gltf_encoding() -> None:
    plain = MaterialSpec("brick", "#a4503a", roughness=0.9)
    doc = plain.to_gltf()
    assert doc["name"] == "brick"
    assert "alphaMode" not in doc
    assert "emissiveFactor" not in doc

    glass = MaterialSpec("window_glass", "#dceef2", roughness=0.05, alpha=0.35, double_sided=True)
    gdoc = glass.to_gltf()
    assert gdoc["alphaMode"] == "BLEND"
    assert gdoc["doubleSided"] is True

    glow = MaterialSpec("glass_lit", "#ffd27d", emissive="#ffbe55", emissive_strength=2.5)
    ldoc = glow.to_gltf()
    assert "emissiveFactor" in ldoc
    assert ldoc["extensions"][EMISSIVE_STRENGTH_EXT]["emissiveStrength"] == 2.5

    for kwargs in (
        {"name": "", "colour": "#ffffff"},
        {"name": "x", "colour": "nope"},
        {"name": "x", "colour": "#ffffff", "metallic": 1.5},
        {"name": "x", "colour": "#ffffff", "roughness": -0.1},
        {"name": "x", "colour": "#ffffff", "alpha": 2.0},
        {"name": "x", "colour": "#ffffff", "emissive_strength": -1.0},
    ):
        with pytest.raises(ValueError, match=r"Material name|colour|metallic|roughness|alpha|emissive_strength"):
            MaterialSpec(**kwargs)  # type: ignore[arg-type]


def test_opening_validation() -> None:
    Opening(0.5, 0.0, 1.5, 2.0, arch_height=0.5, arch_segments=6)
    with pytest.raises(ValueError, match="positive"):
        Opening(1.0, 0.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="arch_height"):
        Opening(0.0, 0.0, 1.0, 1.0, arch_height=1.0)
    with pytest.raises(ValueError, match="arch_segments"):
        Opening(0.0, 0.0, 1.0, 2.0, arch_segments=1)


def test_primitives_build_valid_deterministic_glb_with_physics_and_recolouring() -> None:
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("wall_brick", "#a4503a", roughness=0.88))
    scene.define_material(MaterialSpec("roof_slate", "#4c545e", roughness=0.72))
    scene.define_material(MaterialSpec("trim_stone", "#ddd6c8", roughness=0.8))
    scene.define_material(MaterialSpec("glass_lit", "#ffd27d", emissive="#ffbe55", emissive_strength=2.0))

    root = scene.add_node("building")
    walls = scene.add_node("walls", parent=root)
    roof = scene.add_node("roof", parent=root)
    door = scene.add_node("door.pivot", parent=root, translation=(-0.5, 0.0, 2.0))
    assert scene.ensure_node("walls") == walls
    assert scene.has_node("walls")
    assert scene.has_material("wall_brick")
    assert scene.material("wall_brick").name == "wall_brick"
    assert scene.node_names == ["building", "walls", "roof", "door.pivot"]
    assert len(scene.material_names) == 4

    w = scene.mesh(walls, "wall_brick")
    w.add_wall_with_openings(
        (-3.0, 0.0, 2.0),
        6.0,
        4.0,
        0.3,
        [Opening(0.8, 0.0, 2.0, 2.4, arch_height=0.45, arch_segments=6), Opening(3.2, 1.0, 4.6, 2.5)],
        facing="pz",
    )
    w.add_wall_with_openings((3.0, 0.0, -2.0), 6.0, 4.0, 0.3, [], facing="nz")
    w.add_wall_with_openings((3.0, 0.0, 2.0), 4.0, 4.0, 0.3, [Opening(1.0, 1.0, 2.5, 2.5)], facing="px")
    w.add_wall_with_openings((-3.0, 0.0, -2.0), 4.0, 4.0, 0.3, [], facing="nx")
    w.add_beveled_box((0.0, -0.25, 0.0), (6.4, 0.5, 4.4), 0.08)
    w.add_beveled_box((0.0, 0.0, 0.0), (0.2, 0.2, 0.2), 0.0)
    w.add_prism([(-1.0, -1.0), (1.0, -1.0), (1.0, 0.2), (0.2, 0.2), (0.2, 1.0), (-1.0, 1.0)], 0.0, 0.5)
    w.add_cylinder((0.0, 1.0, 0.0), 0.3, 0.2, 1.0, segments=8, smooth=False)
    w.add_cylinder((0.0, 1.0, 0.0), 0.3, 0.2, 1.0, segments=8, axis="x", smooth=True)
    w.add_cylinder((0.0, 1.0, 0.0), 0.3, 0.2, 1.0, segments=8, axis="z", smooth=True)
    w.add_cone((0.0, 4.5, 0.0), 0.5, 1.2, segments=8)
    w.add_sphere((0.0, 3.0, 0.0), 0.35, segments=8, rings=6, smooth=True)
    w.add_sphere((1.0, 3.0, 0.0), 0.25, segments=6, rings=4, smooth=False)
    w.add_dome((0.0, 4.0, 0.0), 0.6, 0.5, segments=8, rings=4, smooth=True)
    w.add_dome((0.0, 4.0, 0.0), 0.6, 0.5, segments=6, rings=3, smooth=False)
    w.add_lathe([(0.0, 0.0), (0.2, 0.0), (0.25, 0.2), (0.15, 0.4), (0.0, 0.4)], center=(0.0, 0.0, 0.0), segments=8)
    w.add_lathe([(0.2, 0.0), (0.2, 0.4)], center=(0.0, 0.0, 0.0), segments=6, smooth=False)
    w.add_lathe([(0.1, 0.0)], segments=6)  # ignored
    w.add_torus((0.0, 2.0, 0.0), 0.4, 0.08, major_segs=10, minor_segs=6, axis="z")
    w.add_capsule((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.1)
    w.add_capsule((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), 0.05, 0.03, segments=6, rings=2)
    w.add_tube([(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.4, 0.4, 0.0)], 0.04, segments=6)
    w.add_tube([(0.0, 0.0, 0.0)], 0.04)  # ignored
    w.add_arch((0.0, 1.5, 2.1), 1.4, 0.7, 0.2, 0.12, segments=6, facing="pz")
    w.add_stairs((0.0, 0.0, 2.1), 1.4, 0.5, 0.8, 3, facing="pz")
    assert w.volume_estimate() > 0.0
    w.translate(0.0, 0.5, 0.0)

    r = scene.mesh(roof, "roof_slate")
    rg_gable = r.add_roof(6.0, 4.0, 4.5, 2.0, style="gable", axis="x")
    assert rg_gable.height_at(0.0, 0.0) > rg_gable.height_at(0.0, 2.0)

    t = scene.mesh(door, "trim_stone")
    t.add_box((0.5, 1.0, 0.0), (1.0, 2.0, 0.1))
    g = scene.mesh(walls, "glass_lit")
    g.add_box((0.9, 2.25, 1.9), (1.2, 1.3, 0.05))

    shift = scene.ground_and_center()
    assert math.isfinite(shift[1])
    low, high = scene.bounds()
    assert low[1] == pytest.approx(0.0, abs=1e-4)
    assert high[1] > 6.0

    glb1 = scene.to_glb(physics_static=True)
    glb2 = scene.to_glb(physics_static=True)
    assert glb1 == glb2

    parsed = gltf.Glb(glb1)
    assert parsed.triangles == scene.triangle_count()
    assert PHYSICS_EXT in parsed.doc["extensionsUsed"]
    assert SHAPES_EXT in parsed.doc["extensionsUsed"]
    assert EMISSIVE_STRENGTH_EXT in parsed.doc["extensionsUsed"]
    assert parsed.bounds[0][1] == pytest.approx(0.0, abs=1e-4)

    parts = scene.recolour_parts(
        [
            ("walls", "wall_brick", ("wall_brick",), True),
            ("roof", "roof_slate", ("roof_slate",), False),
            ("missing", "nope", ("nope",), False),
        ]
    )
    assert [p.id for p in parts] == ["walls", "roof"]
    repainted = colours.recolour_glb(glb1, parts, {"walls": "#388e3c"})
    assert gltf.Glb(repainted).triangles == parsed.triangles
    remat = materials.with_materials(glb1, parts, {"roof": materials.Look(name="slate", colour="#3b434c")})
    assert gltf.Glb(remat).triangles == parsed.triangles
    png = still.draw(parsed, size=64, look="standard")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    dyn = scene.to_glb(physics_mass=50.0)
    assert gltf.Glb(dyn).doc["nodes"][-1]["extensions"][PHYSICS_EXT]["motion"]["mass"] == 50.0


def test_per_part_physics_joints_manifest_and_move_clip() -> None:
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("wall", "#a4503a"))
    scene.define_material(MaterialSpec("wood", "#7a4a2b"))
    scene.define_material(MaterialSpec("brass", "#c9a94f", metallic=1.0, roughness=0.3))

    base = scene.add_part("base", mass=0.0, role="foundation")
    scene.mesh(base, "wall").add_box((0.0, 0.2, 0.0), (2.0, 0.4, 2.0))
    door = scene.add_part(
        "door", parent=base, mass=20.0, origin=(-0.5, 1.0, 1.0), role="door_leaf", breakable=True, break_force=800.0
    )
    scene.mesh(door, "wood").add_box((0.0, 1.0, 1.0), (1.0, 1.8, 0.08))
    est = scene.estimate_part_mass(door, 700.0)
    assert est > 20.0
    scene.set_part_mass(door, 25.0)
    prop = scene.add_part("crate", parent=base, mass=5.0, origin=(0.5, 0.6, 0.0), collider="convex_hull", role="prop")
    scene.mesh(prop, "wood").add_box((0.5, 0.6, 0.0), (0.4, 0.4, 0.4))
    hand = scene.add_part("hand", parent=base, mass=1.0, origin=(0.0, 2.0, 1.0), collider="none", role="clock_hand")
    scene.mesh(hand, "brass").add_box((0.0, 2.3, 1.0), (0.06, 0.6, 0.03))
    slider = scene.add_part("drawer", parent=base, mass=4.0, origin=(0.0, 0.5, 0.0), role="drawer")
    scene.mesh(slider, "wood").add_box((0.0, 0.5, 0.0), (0.5, 0.2, 0.4))

    scene.add_joint(
        PhysicsJoint(
            "door_hinge",
            "hinge",
            base,
            door,
            origin=(-0.5, 1.0, 1.0),
            axis=(0.0, 1.0, 0.0),
            lower=0.0,
            upper=1.5,
            break_force=800.0,
            break_torque=50.0,
        )
    )
    scene.add_joint(PhysicsJoint("hand_spin", "spin", base, hand, origin=(0.0, 2.0, 1.0), axis=(0.0, 0.0, 1.0)))
    scene.add_joint(
        PhysicsJoint(
            "drawer_slide", "slide", base, slider, origin=(0.0, 0.5, 0.0), axis=(0.0, 0.0, 1.0), lower=0.0, upper=0.35
        )
    )
    scene.add_joint(
        PhysicsJoint(
            "crate_fixed", "fixed", base, prop, origin=(0.5, 0.4, 0.0), axis=(-1.0, 0.0, 0.0), break_force=300.0
        )
    )
    assert len(scene.joints) == 4

    scene.ground_and_center()
    manifest = scene.part_manifest()
    assert [m.name for m in manifest] == ["base", "door", "crate", "hand", "drawer"]
    by_name = {m.name: m for m in manifest}
    assert by_name["door"].breakable is True
    assert by_name["door"].joint_kind == "hinge"
    assert by_name["door"].mass_kg == 25.0

    glb = scene.to_glb(per_part_physics=True, include_move_clip=True, scene_extras={"building_type": "bakery"})
    parsed = gltf.Glb(glb)
    assert parsed.doc["scenes"][0]["extras"]["strata"]["building_type"] == "bakery"
    assert len(parsed.doc["extensions"][PHYSICS_EXT]["physicsJoints"]) == 4
    assert parsed.doc["animations"][0]["name"] == "move"
    assert len(parsed.doc["animations"][0]["channels"]) == 3
    assert parsed.bounds[0][1] == pytest.approx(0.0, abs=1e-4)

    with pytest.raises(ValueError, match="mass"):
        scene.add_part("bad_mass", mass=-1.0)
    with pytest.raises(ValueError, match="mass"):
        scene.set_part_mass(door, -5.0)
    with pytest.raises(ValueError, match="Duplicate"):
        scene.add_part("base")
    with pytest.raises(KeyError, match="Parent"):
        scene.add_part("orphan", parent="missing")
    with pytest.raises(ValueError, match="Duplicate joint"):
        scene.add_joint(PhysicsJoint("door_hinge", "fixed", base, door))
    with pytest.raises(KeyError, match="unknown node"):
        scene.add_joint(PhysicsJoint("bad_end", "fixed", base, "ghost"))
    with pytest.raises(ValueError, match="already hangs"):
        scene.add_joint(PhysicsJoint("dup_child", "fixed", base, door))
    a = scene.add_part("cy_a", parent=base)
    b = scene.add_part("cy_b", parent=base)
    scene.add_joint(PhysicsJoint("j1", "fixed", a, b))
    with pytest.raises(ValueError, match="cycle"):
        scene.add_joint(PhysicsJoint("j2", "fixed", b, a))
    c = scene.add_part("cy_c", parent=base)
    with pytest.raises(ValueError, match="non-zero"):
        scene.add_joint(PhysicsJoint("bad_axis", "hinge", base, c, axis=(0.0, 0.0, 0.0), lower=0.0, upper=1.0))
    with pytest.raises(ValueError, match="lower <= 0 <= upper"):
        scene.add_joint(PhysicsJoint("bad_lim", "hinge", base, c, lower=0.2, upper=1.0))


@pytest.mark.parametrize("style", ["gable", "hip", "gambrel", "mansard", "shed", "pyramid"])
@pytest.mark.parametrize("axis", ["x", "z"])
def test_all_roof_styles_and_axes(style: str, axis: str) -> None:
    mb = MeshBuilder()
    rg = mb.add_roof(6.0, 4.0, 3.0, 2.0, style=style, axis=axis)  # type: ignore[arg-type]
    assert not mb.empty()
    assert rg.ridge_y > rg.eave_y
    assert rg.height_at(0.0, 0.0) >= rg.height_at(rg.half_w, rg.half_d) - 1e-6
    if style in ("gable", "gambrel", "hip"):
        assert rg.ridge_half_len > 0.0
        if style == "hip":
            assert rg.axis == "x"
            assert rg.ridge_half_len < rg.half_w
    elif style in ("shed", "pyramid"):
        assert rg.ridge_half_len == 0.0


def test_non_part_child_under_part_stays_aligned_after_ground_and_center() -> None:
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("wall", "#a4503a"))
    scene.define_material(MaterialSpec("glass", "#bdd8e6"))
    roof = scene.add_part("roof_main", mass=100.0, origin=(0.0, 4.5, 0.0), role="roof")
    scene.mesh(roof, "wall").add_box((0.0, 4.5, 0.0), (4.0, 1.0, 4.0))
    child = scene.add_node("dormer_pane", parent=roof)
    scene.mesh(child, "glass").add_box((0.0, 4.7, 1.9), (0.8, 0.6, 0.1))

    scene.ground_and_center()
    expected_low, expected_high = scene.bounds()
    parsed = gltf.Glb(scene.to_glb(per_part_physics=True))
    assert parsed.bounds[0] == pytest.approx(expected_low, abs=1e-4)
    assert parsed.bounds[1] == pytest.approx(expected_high, abs=1e-4)


def test_hip_roof_deep_orientation_and_builder_errors() -> None:
    mb = MeshBuilder()
    assert mb.bounds() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert mb.volume_estimate() == 0.0
    rg = mb.add_roof(3.0, 7.0, 2.0, 1.8, style="hip", axis="z")
    assert rg.half_d > rg.half_w
    mb.add_polygon([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    mb.add_prism([(0.0, 0.0), (1.0, 0.0)], 0.0, 1.0)
    mb.add_extruded_xy([(0.0, 0.0), (1.0, 0.0)], 0.0, 1.0)
    mb.add_extruded_zy([(0.0, 0.0), (1.0, 0.0)], 0.0, 1.0)
    mb.add_quad((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), flip=True)
    mb.add_polygon(
        [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (1.0, 2.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
        flip=True,
    )

    scene = SceneBuilder()
    assert scene.bounds() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert scene.recolour_parts([]) == []
    with pytest.raises(ValueError, match="empty scene"):
        scene.to_glb()
    scene.add_node("a")
    with pytest.raises(ValueError, match="Duplicate"):
        scene.add_node("a")
    with pytest.raises(KeyError, match="Parent"):
        scene.add_node("b", parent="nope")
    with pytest.raises(KeyError, match="Unknown node"):
        scene.mesh("nope", "m")
    with pytest.raises(KeyError, match="Unknown material"):
        scene.mesh("a", "m")


def test_coderabbit_geometry_and_transform_regressions() -> None:
    import numpy as np

    # #1: Hip roof flat ridge height matches mesh ridge elevation; pyramid stays separate.
    hip_mb = MeshBuilder()
    rg_hip = hip_mb.add_roof(6.0, 4.0, 0.0, 2.0, style="hip", overhang_x=0.0, overhang_z=0.0, thickness=0.16)
    _, hip_hi = hip_mb.bounds()
    assert rg_hip.ridge_y == pytest.approx(hip_hi[1], abs=1e-6)
    assert rg_hip.height_at(1.0, 0.0) == pytest.approx(rg_hip.ridge_y, abs=1e-5)
    assert rg_hip.height_at(rg_hip.half_w, 0.0) == pytest.approx(rg_hip.eave_y, abs=1e-5)
    assert rg_hip.height_at(0.0, rg_hip.half_d) == pytest.approx(rg_hip.eave_y, abs=1e-5)

    hip_z_mb = MeshBuilder()
    rg_hip_z = hip_z_mb.add_roof(4.0, 6.0, 0.0, 2.0, style="hip", overhang_x=0.0, overhang_z=0.0, thickness=0.16)
    assert rg_hip_z.axis == "z"
    assert rg_hip_z.height_at(0.0, 1.0) == pytest.approx(rg_hip_z.ridge_y, abs=1e-5)

    pyr_mb = MeshBuilder()
    rg_pyr = pyr_mb.add_roof(6.0, 4.0, 0.0, 2.0, style="pyramid", overhang_x=0.0, overhang_z=0.0, thickness=0.16)
    assert rg_pyr.height_at(1.0, 0.0) < rg_pyr.ridge_y

    # #2: Open single-face box uses translation-invariant AABB fallback; closed box is exact.
    open_a = MeshBuilder()
    open_a.add_box((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), faces=("pz",))
    open_b = MeshBuilder()
    open_b.add_box((0.0, 0.0, 4.0), (1.0, 1.0, 1.0), faces=("pz",))
    assert open_a.volume_estimate() == pytest.approx(open_b.volume_estimate(), abs=1e-6)
    closed = MeshBuilder()
    closed.add_box((5.0, -3.0, 2.0), (2.0, 3.0, 4.0))
    assert closed.volume_estimate() == pytest.approx(24.0, abs=1e-5)

    # #3: Self-merge terminates and doubles triangles.
    sm = MeshBuilder()
    sm.add_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    tri_before = len(sm.indices) // 3
    sm.merge(sm, offset=(2.0, 0.0, 0.0))
    assert len(sm.indices) // 3 == tri_before * 2

    # #4: Negative scale merge flips normals and winding so faces point outward.
    src_box = MeshBuilder()
    src_box.add_box((1.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    mirrored = MeshBuilder()
    mirrored.merge(src_box, scale=(-1.0, 1.0, 1.0))
    for i in range(0, len(mirrored.indices), 3):
        a, b, c = (mirrored.positions[mirrored.indices[i + k]] for k in range(3))
        fn = np.cross(np.subtract(b, a), np.subtract(c, a))
        center = (np.add(np.add(a, b), c) / 3.0) - np.array([-1.0, 0.0, 0.0])
        assert float(np.dot(fn, center)) > 0.0
        assert float(np.dot(fn, mirrored.normals[mirrored.indices[i]])) > 0.0

    # #5: Extruded XY and ZY side faces point outward (-Y on bottom edge).
    ex_xy = MeshBuilder()
    ex_xy.add_extruded_xy([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 0.0, 1.0)
    assert any(n[1] < -0.9 for n in ex_xy.normals)
    for i in range(0, len(ex_xy.indices), 3):
        a, b, c = (ex_xy.positions[ex_xy.indices[i + k]] for k in range(3))
        fn = np.cross(np.subtract(b, a), np.subtract(c, a))
        center = (np.add(np.add(a, b), c) / 3.0) - np.array([0.5, 0.5, 0.5])
        assert float(np.dot(fn, center)) > 0.0

    ex_zy = MeshBuilder()
    ex_zy.add_extruded_zy([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)], 0.0, 1.0)
    assert any(n[1] < -0.9 for n in ex_zy.normals)
    for i in range(0, len(ex_zy.indices), 3):
        a, b, c = (ex_zy.positions[ex_zy.indices[i + k]] for k in range(3))
        fn = np.cross(np.subtract(b, a), np.subtract(c, a))
        center = (np.add(np.add(a, b), c) / 3.0) - np.array([0.5, 0.5, 0.5])
        assert float(np.dot(fn, center)) > 0.0

    # #6: Sloping lathe endpoints use slope-derived normals (smooth and flat).
    for smooth in (True, False):
        cone_up = MeshBuilder()
        cone_up.add_lathe([(1.0, 0.0), (0.0, 1.0)], segments=8, smooth=smooth)
        assert all(n[1] < 0.9 for n in cone_up.normals)
        assert all(math.hypot(n[0], n[2]) > 0.5 for n in cone_up.normals)
        cone_dn = MeshBuilder()
        cone_dn.add_lathe([(0.0, 0.0), (1.0, 1.0)], segments=8, smooth=smooth)
        assert all(n[1] < -0.5 and math.hypot(n[0], n[2]) > 0.5 for n in cone_dn.normals)

    # #7: Right-handed capsule basis agrees with outward winding.
    cap = MeshBuilder()
    cap.add_capsule((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.15, segments=8, rings=3)
    for i in range(0, len(cap.indices), 3):
        a, b, c = (cap.positions[cap.indices[i + k]] for k in range(3))
        fn = np.cross(np.subtract(b, a), np.subtract(c, a))
        if np.linalg.norm(fn) > 1e-8:
            assert float(np.dot(fn, cap.normals[cap.indices[i]])) > 0.0

    # #8: Wall opening reveals point inward into the opening (+X, -X, +Y, -Y on "pz").
    wall = MeshBuilder()
    wall.add_wall_with_openings((0.0, 0.0, 0.0), 4.0, 3.0, 0.4, [Opening(1.0, 0.5, 3.0, 2.0)], facing="pz")
    reveal_normals = {"left": [], "right": [], "sill": [], "head": []}
    for i in range(0, len(wall.indices), 3):
        a, b, c = (wall.positions[wall.indices[i + k]] for k in range(3))
        mid = np.add(np.add(a, b), c) / 3.0
        fn = np.cross(np.subtract(b, a), np.subtract(c, a))
        fn = fn / np.linalg.norm(fn)
        if abs(mid[0] - 1.0) < 1e-4 and 0.5 < mid[1] < 2.0 and -0.39 < mid[2] < -0.01:
            reveal_normals["left"].append(float(fn[0]))
        elif abs(mid[0] - 3.0) < 1e-4 and 0.5 < mid[1] < 2.0 and -0.39 < mid[2] < -0.01:
            reveal_normals["right"].append(float(fn[0]))
        elif abs(mid[1] - 0.5) < 1e-4 and 1.0 < mid[0] < 3.0 and -0.39 < mid[2] < -0.01:
            reveal_normals["sill"].append(float(fn[1]))
        elif abs(mid[1] - 2.0) < 1e-4 and 1.0 < mid[0] < 3.0 and -0.39 < mid[2] < -0.01:
            reveal_normals["head"].append(float(fn[1]))
    assert reveal_normals["left"]
    assert all(v > 0.9 for v in reveal_normals["left"])
    assert reveal_normals["right"]
    assert all(v < -0.9 for v in reveal_normals["right"])
    assert reveal_normals["sill"]
    assert all(v > 0.9 for v in reveal_normals["sill"])
    assert reveal_normals["head"]
    assert all(v < -0.9 for v in reveal_normals["head"])

    # #9: Full node transforms (scale + rotation) applied to bounds and ground_and_center.
    sc = SceneBuilder()
    sc.define_material(MaterialSpec("m", "#aaaaaa"))
    scaled = sc.add_node("scaled", scale=(2.0, 2.0, 2.0))
    sc.mesh(scaled, "m").add_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    lo, hi = sc.bounds()
    assert lo == pytest.approx((-2.0, -2.0, -2.0), abs=1e-5)
    assert hi == pytest.approx((2.0, 2.0, 2.0), abs=1e-5)
    sc.ground_and_center()
    parsed = gltf.Glb(sc.to_glb(physics_static=True))
    assert parsed.bounds[0][1] == pytest.approx(0.0, abs=1e-4)
    assert parsed.bounds[1][1] == pytest.approx(4.0, abs=1e-4)
    assert parsed.doc["extensions"][SHAPES_EXT]["shapes"][0]["box"]["size"][1] == pytest.approx(4.0, abs=1e-3)

    # #10: Float32 precision in accessor min/max bounds.
    sc_prec = SceneBuilder()
    sc_prec.define_material(MaterialSpec("m", "#aaaaaa"))
    n_prec = sc_prec.add_node("p")
    sc_prec.mesh(n_prec, "m").add_triangle((0.123456789, 0.0, 0.0), (0.987654321, 0.0, 0.0), (0.5, 0.876543219, 0.0))
    p_glb = gltf.Glb(sc_prec.to_glb())
    pos_acc = p_glb.doc["accessors"][p_glb.doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    pts = p_glb.surfaces[0].points
    assert pos_acc["min"][0] <= float(pts[:, 0].min())
    assert pos_acc["max"][0] >= float(pts[:, 0].max())

    # #11: World-space add_part under 180-deg Y-rotated parent stays at authored world X=+1.
    sc_rot = SceneBuilder()
    sc_rot.define_material(MaterialSpec("m", "#aaaaaa"))
    rot_parent = sc_rot.add_node("rot_p", rotation=(0.0, 1.0, 0.0, 0.0))
    wp = sc_rot.add_part("world_part", parent=rot_parent, origin=(1.0, 0.0, 0.0), mass=2.0)
    sc_rot.mesh(wp, "m").add_box((1.0, 0.5, 0.0), (0.4, 1.0, 0.4))
    r_glb = gltf.Glb(sc_rot.to_glb(per_part_physics=True))
    assert r_glb.bounds[0][0] == pytest.approx(0.8, abs=1e-4)
    assert r_glb.bounds[1][0] == pytest.approx(1.2, abs=1e-4)

    # #13: Sibling slide joint keeps child B at world X=3 at t=0 and slides by upper at peak.
    sc_sib = SceneBuilder()
    sc_sib.define_material(MaterialSpec("m", "#aaaaaa"))
    pa = sc_sib.add_part("a", origin=(1.0, 0.0, 0.0), mass=0.0)
    sc_sib.mesh(pa, "m").add_box((1.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    pb = sc_sib.add_part("b", origin=(3.0, 0.0, 0.0), mass=2.0)
    sc_sib.mesh(pb, "m").add_box((3.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    sc_sib.add_joint(
        PhysicsJoint("ab_slide", "slide", pa, pb, origin=(3.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), lower=0.0, upper=0.5)
    )
    sib_glb = gltf.Glb(sc_sib.to_glb(per_part_physics=True, include_move_clip=True))
    b_idx = next(i for i, s in enumerate(sib_glb.surfaces) if float(s.points[:, 0].mean()) > 2.0)
    b_t0 = sib_glb.posed(0, 0.0)[b_idx].points[:, 0]
    b_t1 = sib_glb.posed(0, 1.5)[b_idx].points[:, 0]
    assert float(b_t0.mean()) == pytest.approx(3.0, abs=1e-4)
    assert float(b_t1.mean()) == pytest.approx(3.5, abs=1e-4)

    # #14: Hinge joint rotates around joint.origin=(1,0,0), keeping vertex at (1,0,0) stationary.
    sc_hinge = SceneBuilder()
    sc_hinge.define_material(MaterialSpec("m", "#aaaaaa"))
    h_base = sc_hinge.add_part("hb", origin=(0.0, 0.0, 0.0), mass=0.0)
    sc_hinge.mesh(h_base, "m").add_box((0.0, 0.0, 0.0), (0.2, 0.2, 0.2))
    h_door = sc_hinge.add_part("hd", parent=h_base, origin=(0.0, 0.0, 0.0), mass=5.0)
    sc_hinge.mesh(h_door, "m").add_triangle((1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 1.0, 0.0))
    sc_hinge.add_joint(
        PhysicsJoint(
            "hinge_off",
            "hinge",
            h_base,
            h_door,
            origin=(1.0, 0.0, 0.0),
            axis=(0.0, 1.0, 0.0),
            lower=0.0,
            upper=math.pi * 0.5,
        )
    )
    h_glb = gltf.Glb(sc_hinge.to_glb(per_part_physics=True, include_move_clip=True))
    hd_idx = next(i for i, s in enumerate(h_glb.surfaces) if len(s.points) == 3)
    for t in (0.0, 0.75, 1.5):
        hinge_v = h_glb.posed(0, t)[hd_idx].points[0]
        assert hinge_v == pytest.approx([1.0, 0.0, 0.0], abs=1e-4)


def test_alike_vertices_and_repeated_pieces_are_written_once() -> None:
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("wall", "#a4503a"))
    for i in range(2):
        post = scene.add_part(f"post_{i}", origin=(float(i), 0.0, 0.0))
        box = scene.mesh(post, "wall")
        box.add_box((float(i), 0.5, 0.0), (0.2, 1.0, 0.2))
        box.add_box((float(i), 0.5, 0.0), (0.2, 1.0, 0.2))  # the same corners again
    doc = gltf.Glb(scene.to_glb()).doc
    first, second = (m["primitives"][0] for m in doc["meshes"])
    # Two meshes, one set of places, normals and triangles. Their UVs differ: they are laid from where a box stands.
    assert first["indices"] == second["indices"]
    for name in ("POSITION", "NORMAL"):
        assert first["attributes"][name] == second["attributes"][name]
    assert doc["accessors"][first["attributes"]["POSITION"]]["count"] == 24  # four a face, not forty eight
    assert doc["accessors"][first["indices"]]["count"] == 72  # every triangle is still there


def test_remove_part_prunes_descendants_and_joints() -> None:
    sc = SceneBuilder()
    sc.define_material(MaterialSpec("m", "#aaaaaa"))
    root = sc.add_part("root", origin=(0.0, 0.0, 0.0), mass=0.0)
    sc.mesh(root, "m").add_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    child = sc.add_part("child", parent=root, origin=(1.0, 0.0, 0.0), mass=5.0)
    sc.mesh(child, "m").add_box((1.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    leaf = sc.add_node("leaf", parent=child)
    sc.mesh(leaf, "m").add_box((1.2, 0.0, 0.0), (0.2, 0.2, 0.2))
    sc.add_joint(PhysicsJoint("j1", "fixed", root, child, origin=(0.5, 0.0, 0.0)))

    assert sc.remove_part("missing") == []
    removed = sc.remove_part("child")
    assert set(removed) == {"child", "leaf"}
    assert "child" not in sc.node_names
    assert "leaf" not in sc.node_names
    assert sc.joints == []
    out = gltf.Glb(sc.to_glb(per_part_physics=True))
    assert len(out.surfaces) == 1
