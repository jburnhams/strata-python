import pytest

from strata_python import colours, materials
from strata_python.model3d import gltf, kit, still
from strata_python.model3d.builder import PHYSICS_EXT, MaterialSpec, SceneBuilder
from strata_python.model3d.params import SeededRNG


def test_colour_helpers() -> None:
    rng = SeededRNG(5)
    shades = kit.wood_shades("#6e4326", rng, count=4)
    assert len(shades) == 4
    assert all(colours.hex_value(s) == s for s in shades)
    lighter = kit.shift_lightness("#6e4326", 0.1)
    assert lighter != "#6e4326"
    assert kit.jitter_hex("#a4503a", rng) != ""


def test_potion_shop_corner_and_building_kit_helpers_produce_valid_physics_glb() -> None:
    rng = SeededRNG(7)
    scene = SceneBuilder()
    woods = []
    for i, hex_c in enumerate(kit.wood_shades("#6e4326", rng, 4)):
        name = f"wood_{i}"
        scene.define_material(MaterialSpec(name, hex_c, roughness=0.78))
        woods.append(name)
    scene.define_material(MaterialSpec("dark_wood", "#3c2618", roughness=0.75))
    scene.define_material(MaterialSpec("brass", "#c9a94f", metallic=1.0, roughness=0.3))
    scene.define_material(MaterialSpec("glass", "#cfe7f0", roughness=0.08, alpha=0.35))
    scene.define_material(MaterialSpec("glow", "#ffbe55", emissive="#ffaa33", emissive_strength=2.5))
    scene.define_material(MaterialSpec("cork", "#8f6b42", roughness=0.9))
    scene.define_material(MaterialSpec("pot_a", "#d94f30", emissive="#d94f30", emissive_strength=1.2))
    scene.define_material(MaterialSpec("pot_b", "#4ab864", emissive="#4ab864", emissive_strength=1.2))
    scene.define_material(MaterialSpec("book_a", "#5c2a3a", roughness=0.85))
    scene.define_material(MaterialSpec("book_b", "#2a4a66", roughness=0.85))
    scene.define_material(MaterialSpec("foliage", "#4f7a3e", roughness=0.9))
    scene.define_material(MaterialSpec("flower", "#e05a6d", roughness=0.85))
    scene.define_material(MaterialSpec("roof", "#4c545e", roughness=0.72))
    scene.define_material(MaterialSpec("plaster", "#ece4d4", roughness=0.9))
    scene.define_material(MaterialSpec("awning_a", "#b83b32", roughness=0.88))
    scene.define_material(MaterialSpec("awning_b", "#f4eedc", roughness=0.88))
    scene.define_material(MaterialSpec("dial", "#f7f3e8", roughness=0.5))

    root = scene.add_part("room", mass=0.0, role="foundation")
    kit.add_plank_surface(scene, root, woods, (-3.0, 0.0, -2.0), 6.0, 4.0, facing="py", rng=rng)
    kit.add_plank_surface(scene, root, woods, (-3.0, 0.0, -2.0), 6.0, 3.6, facing="pz", rng=rng)
    kit.add_timber_frame(scene, root, "dark_wood", (-3.0, 0.0, -1.96), 6.0, 3.6, facing="pz")

    kit.add_framed_window(
        scene,
        parent=root,
        name="win_1",
        center=(-1.8, 2.0, -1.9),
        width=1.2,
        height=1.4,
        depth=0.2,
        facing="pz",
        frame_mat="dark_wood",
        glass_mat="glass",
        sill_mat="plaster",
        lintel_mat="plaster",
        lintel="pediment",
        shutters=True,
        shutter_mat="book_b",
        flower_box=True,
        foliage_mat="foliage",
        flower_mat="flower",
        detail=4,
    )
    kit.add_framed_window(
        scene,
        parent=root,
        name="win_arch",
        center=(0.0, 2.0, -1.9),
        width=1.0,
        height=1.4,
        depth=0.2,
        facing="pz",
        frame_mat="dark_wood",
        glass_mat="glass",
        arch_height=0.3,
        damaged=True,
        physics=False,
    )
    kit.add_panelled_door(
        scene,
        parent=root,
        name="door_1",
        bottom_center=(1.8, 0.0, -1.9),
        width=1.0,
        height=2.1,
        depth=0.2,
        facing="pz",
        frame_mat="dark_wood",
        door_mat=woods[0],
        hardware_mat="brass",
        style="panel",
        fanlight=True,
        glass_mat="glass",
        detail=4,
    )
    kit.add_panelled_door(
        scene,
        parent=root,
        name="door_barn",
        bottom_center=(0.0, 0.0, 2.0),
        width=1.2,
        height=2.0,
        depth=0.2,
        facing="nz",
        frame_mat="dark_wood",
        door_mat=woods[1],
        hardware_mat="brass",
        style="barn",
        arch_height=0.3,
        detail=3,
        physics=False,
    )
    kit.add_awning(
        scene,
        parent=root,
        name="awning_1",
        origin=(0.0, 2.8, -1.8),
        width=2.8,
        depth=0.9,
        drop=0.45,
        facing="pz",
        mat_a="awning_a",
        mat_b="awning_b",
        bracket_mat="brass",
        detail=4,
    )
    kit.add_hanging_sign(
        scene,
        parent=root,
        name="sign_1",
        mount_point=(2.5, 2.7, -1.8),
        width=0.7,
        height=0.45,
        facing="pz",
        bracket_mat="brass",
        board_mat=woods[2],
        trim_mat="dark_wood",
    )
    chim_parts, smoke = kit.add_chimney_stack(
        scene,
        parent=root,
        name="chim_1",
        base_center=(-2.2, 3.6, -1.5),
        width=0.8,
        depth=0.6,
        height=1.5,
        stack_mat="plaster",
        cap_mat="roof",
        pot_mat="pot_a",
        pots=2,
        detail=4,
    )
    assert len(chim_parts) == 3
    assert smoke[1] > 5.0
    kit.add_roof_dormer(
        scene,
        parent=root,
        name="dormer_1",
        base_center=(0.0, 3.6, -1.5),
        width=1.2,
        height=1.1,
        depth=0.9,
        facing="pz",
        wall_mat="plaster",
        roof_mat="roof",
        frame_mat="dark_wood",
        glass_mat="glass",
        detail=3,
    )
    kit.add_column(
        scene,
        node=root,
        base_center=(-2.6, 0.0, 1.5),
        radius=0.14,
        height=2.6,
        mat="plaster",
        capital_mat="dark_wood",
        detail=4,
    )
    kit.add_balustrade(
        scene,
        node=root,
        p0=(-2.6, 0.0, 1.5),
        p1=(-0.8, 0.0, 1.5),
        height=0.9,
        rail_mat="dark_wood",
        post_mat="plaster",
        detail=4,
    )
    kit.add_clock_face(
        scene,
        parent=root,
        name="clock_1",
        center=(1.8, 3.1, -1.85),
        radius=0.45,
        facing="pz",
        rim_mat="brass",
        face_mat="dial",
        hand_mat="dark_wood",
    )
    kit.add_shelf_with_clutter(
        scene,
        parent=root,
        name="shelf_1",
        origin=(0.2, 1.6, -1.65),
        width=2.2,
        depth=0.35,
        shelf_mat="dark_wood",
        glass_mat="glass",
        cork_mat="cork",
        bottle_mats=("pot_a", "pot_b"),
        book_mats=("book_a", "book_b"),
        rng=rng,
    )
    kit.add_lantern(
        scene,
        parent=root,
        name="lantern_1",
        position=(-0.5, 2.8, -1.85),
        metal_mat="brass",
        glow_mat="glow",
        wall_mounted=True,
    )
    kit.add_barrel(
        scene,
        parent=root,
        name="barrel_1",
        base_center=(-2.0, 0.0, -1.1),
        radius=0.32,
        height=0.82,
        wood_mat=woods[1],
        hoop_mat="brass",
    )
    kit.add_counter(
        scene,
        parent=root,
        name="counter_1",
        base_center=(1.2, 0.0, 0.4),
        width=2.2,
        depth=0.75,
        height=0.95,
        front_mats=woods,
        top_mat="dark_wood",
        rng=rng,
    )
    kit.add_crate(
        scene,
        parent=root,
        name="crate_1",
        base_center=(-1.2, 0.0, -1.0),
        size=(0.55, 0.5, 0.55),
        wood_mat=woods[3],
        trim_mat="dark_wood",
    )
    kit.add_street_lamp(
        scene,
        parent=root,
        name="lamp_1",
        base_center=(2.6, 0.0, 1.4),
        height=2.8,
        post_mat="dark_wood",
        glow_mat="glow",
    )
    kit.add_bench(
        scene,
        parent=root,
        name="bench_1",
        base_center=(0.6, 0.0, 1.4),
        length=1.5,
        wood_mat=woods[0],
        metal_mat="dark_wood",
    )
    kit.add_tree(
        scene,
        parent=root,
        name="tree_1",
        base_center=(-2.4, 0.0, 0.2),
        height=3.0,
        trunk_mat="dark_wood",
        foliage_mat="foliage",
        style="round",
        rng=rng,
    )
    kit.add_tree(
        scene,
        parent=root,
        name="tree_2",
        base_center=(2.4, 0.0, -0.2),
        height=3.2,
        trunk_mat="dark_wood",
        foliage_mat="foliage",
        style="conifer",
        rng=rng,
    )

    scene.ground_and_center()
    glb = scene.to_glb(per_part_physics=True, include_move_clip=True)
    parsed = gltf.Glb(glb)
    assert parsed.triangles > 2000
    assert len(parsed.doc["extensions"][PHYSICS_EXT]["physicsJoints"]) >= 10
    assert parsed.doc["animations"][0]["name"] == "move"

    parts = scene.recolour_parts([("roof", "roof", ("roof",), True), ("plaster", "plaster", ("plaster",), False)])
    assert gltf.Glb(colours.recolour_glb(glb, parts, {"roof": "#7a3b3b"})).triangles == parsed.triangles
    assert (
        gltf.Glb(
            materials.with_materials(glb, parts, {"plaster": materials.Look(name="plaster", colour="#e8e0d0")})
        ).triangles
        == parsed.triangles
    )
    png = still.draw(parsed, size=96, look="standard")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(ValueError, match="at least one material"):
        kit.add_plank_surface(scene, root, [], (0.0, 0.0, 0.0), 1.0, 1.0)


def test_kit_helpers_without_physics_and_low_detail() -> None:
    scene = SceneBuilder()
    for name, col in (
        ("wood", "#6e4326"),
        ("trim", "#ddd6c8"),
        ("metal", "#44484d"),
        ("glass", "#cfe7f0"),
        ("glow", "#ffbe55"),
        ("roof", "#4c545e"),
        ("awn_a", "#b83b32"),
        ("awn_b", "#f4eedc"),
        ("fol", "#4f7a3e"),
        ("dial", "#f7f3e8"),
        ("pot", "#b8583c"),
    ):
        scene.define_material(MaterialSpec(name, col))
    root = scene.add_node("static_root")
    kit.add_timber_frame(scene, root, "wood", (0.0, 0.0, 0.0), 4.0, 3.0, facing="pz", diagonals=False, studs=0)
    kit.add_framed_window(
        scene,
        parent=root,
        name="w2",
        center=(0.0, 1.5, 0.0),
        width=1.0,
        height=1.2,
        depth=0.2,
        facing="px",
        frame_mat="wood",
        glass_mat="glass",
        sill_mat="trim",
        lintel_mat="trim",
        lintel="keystone",
        shutters=True,
        shutter_mat="wood",
        detail=2,
        physics=False,
    )
    kit.add_panelled_door(
        scene,
        parent=root,
        name="d2",
        bottom_center=(0.0, 0.0, 0.0),
        width=1.4,
        height=2.1,
        depth=0.2,
        facing="nx",
        frame_mat="trim",
        door_mat="wood",
        hardware_mat="metal",
        style="double",
        detail=2,
        physics=False,
    )
    kit.add_awning(
        scene,
        parent=root,
        name="a2",
        origin=(0.0, 2.4, 0.0),
        width=2.0,
        depth=0.8,
        drop=0.4,
        facing="pz",
        mat_a="awn_a",
        mat_b="awn_b",
        stripes=3,
        detail=2,
        physics=False,
    )
    kit.add_hanging_sign(
        scene,
        parent=root,
        name="s2",
        mount_point=(1.0, 2.2, 0.0),
        width=0.6,
        height=0.4,
        facing="pz",
        bracket_mat="metal",
        board_mat="wood",
        physics=False,
    )
    kit.add_chimney_stack(
        scene,
        parent=root,
        name="c2",
        base_center=(0.0, 3.0, 0.0),
        width=0.7,
        depth=0.6,
        height=1.2,
        stack_mat="trim",
        cap_mat="roof",
        pot_mat="pot",
        pots=1,
        detail=2,
        physics=False,
    )
    kit.add_chimney_stack(
        scene,
        parent=root,
        name="c3",
        base_center=(2.0, 3.0, 0.0),
        width=0.7,
        depth=0.6,
        height=1.2,
        stack_mat="trim",
        cap_mat="roof",
        pot_mat="pot",
        pots=1,
        detail=3,
        physics=False,
    )
    kit.add_roof_dormer(
        scene,
        parent=root,
        name="dm2",
        base_center=(0.0, 3.0, 0.0),
        width=1.0,
        height=1.0,
        depth=0.8,
        facing="pz",
        wall_mat="trim",
        roof_mat="roof",
        frame_mat="wood",
        glass_mat="glass",
        physics=False,
    )
    kit.add_balustrade(
        scene,
        node=root,
        p0=(0.0, 0.0, 0.0),
        p1=(1.5, 0.0, 0.0),
        height=0.9,
        rail_mat="wood",
        post_mat="trim",
        detail=2,
    )
    kit.add_clock_face(
        scene,
        parent=root,
        name="cl2",
        center=(0.0, 2.0, 0.0),
        radius=0.4,
        facing="px",
        rim_mat="metal",
        face_mat="dial",
        hand_mat="metal",
        physics=False,
    )
    kit.add_lantern(
        scene,
        parent=root,
        name="l2",
        position=(0.0, 2.0, 0.0),
        metal_mat="metal",
        glow_mat="glow",
        chain_len=0.0,
        physics=False,
    )
    kit.add_barrel(
        scene,
        parent=root,
        name="b2",
        base_center=(0.0, 0.0, 0.0),
        radius=0.3,
        height=0.7,
        wood_mat="wood",
        hoop_mat="metal",
        physics=False,
    )
    kit.add_counter(
        scene,
        parent=root,
        name="ct2",
        base_center=(0.0, 0.0, 0.0),
        width=1.5,
        depth=0.6,
        height=0.9,
        front_mats=("wood",),
        top_mat="trim",
        physics=False,
    )
    kit.add_crate(
        scene,
        parent=root,
        name="cr2",
        base_center=(0.0, 0.0, 0.0),
        size=(0.5, 0.5, 0.5),
        wood_mat="wood",
        trim_mat="metal",
        physics=False,
    )
    kit.add_street_lamp(
        scene,
        parent=root,
        name="sl2",
        base_center=(0.0, 0.0, 0.0),
        height=2.8,
        post_mat="metal",
        glow_mat="glow",
        physics=False,
    )
    kit.add_bench(
        scene,
        parent=root,
        name="bn2",
        base_center=(0.0, 0.0, 0.0),
        length=1.4,
        wood_mat="wood",
        metal_mat="metal",
        physics=False,
    )
    kit.add_tree(
        scene,
        parent=root,
        name="tr2",
        base_center=(0.0, 0.0, 0.0),
        height=3.0,
        trunk_mat="wood",
        foliage_mat="fol",
        style="round",
        physics=False,
    )
    kit.add_potion_bottle(
        scene,
        parent=root,
        name="pb2",
        base_center=(0.0, 0.0, 0.0),
        radius=0.1,
        glass_mat="glass",
        liquid_mat="glow",
        cork_mat="wood",
        physics=False,
    )
    kit.add_book_stack(
        scene,
        node=root,
        origin=(0.0, 0.0, 0.0),
        count=3,
        materials=("wood", "awn_a"),
        rng=SeededRNG(3),
    )
    assert scene.triangle_count() > 500


def test_street_lamp_collider_covers_head_and_kit_matches_with_or_without_physics() -> None:
    # #12: Street lamp box collider covers attached non-part lantern head.
    lamp_scene = SceneBuilder()
    lamp_scene.define_material(MaterialSpec("iron", "#2c2e33", metallic=0.8, roughness=0.4))
    lamp_scene.define_material(MaterialSpec("glow", "#ffd27d", emissive="#ffbe55"))
    base = lamp_scene.add_part("base", mass=0.0)
    lamp_scene.mesh(base, "iron").add_box((0.0, -0.05, 0.0), (1.0, 0.1, 1.0))
    kit.add_street_lamp(
        lamp_scene,
        parent=base,
        name="lamp",
        base_center=(0.0, 0.0, 0.0),
        height=3.0,
        post_mat="iron",
        glow_mat="glow",
        physics=True,
    )
    manifest = {m.name: m for m in lamp_scene.part_manifest()}
    assert manifest["lamp"].bounds_max[1] > 2.9
    l_glb = gltf.Glb(lamp_scene.to_glb(per_part_physics=True))
    lamp_idx = next(i for i, n in enumerate(l_glb.doc["nodes"]) if n.get("name") == "lamp")
    col_node = next(
        l_glb.doc["nodes"][c]
        for c in l_glb.doc["nodes"][lamp_idx]["children"]
        if l_glb.doc["nodes"][c].get("name") == "lamp.collider"
    )
    shape_idx = col_node["extensions"][PHYSICS_EXT]["collider"]["geometry"]["shape"]
    col_h = l_glb.doc["extensions"]["KHR_implicit_shapes"]["shapes"][shape_idx]["box"]["size"][1]
    assert col_h > 2.9

    # #15: Translated and rotated ordinary parent yields identical bounds with physics=True and physics=False.
    def build_under_parent(helper_name: str, use_physics: bool) -> gltf.Glb:
        sc = SceneBuilder()
        for mat_name, col in (
            ("wood", "#7a4e2e"),
            ("trim", "#c9a94f"),
            ("glass", "#cfe7f0"),
            ("fol", "#4f7a3e"),
            ("flw", "#e05a6d"),
            ("iron", "#2c2e33"),
            ("glow", "#ffd27d"),
            ("pot", "#b55239"),
        ):
            sc.define_material(MaterialSpec(mat_name, col))
        parent = sc.add_node("offset_parent", translation=(10.0, 0.0, -2.0), rotation=(0.0, 0.7071068, 0.0, 0.7071068))
        if helper_name == "crate":
            kit.add_crate(
                sc,
                parent=parent,
                name="c",
                base_center=(0.0, 0.0, 0.0),
                size=(1.0, 0.8, 0.6),
                wood_mat="wood",
                trim_mat="trim",
                physics=use_physics,
            )
        elif helper_name == "window":
            kit.add_framed_window(
                sc,
                parent=parent,
                name="w",
                center=(0.0, 1.5, 0.0),
                width=1.2,
                height=1.4,
                depth=0.25,
                facing="pz",
                frame_mat="wood",
                glass_mat="glass",
                shutters=True,
                shutter_mat="trim",
                flower_box=True,
                foliage_mat="fol",
                flower_mat="flw",
                detail=4,
                physics=use_physics,
            )
        elif helper_name == "chimney":
            kit.add_chimney_stack(
                sc,
                parent=parent,
                name="ch",
                base_center=(0.0, 2.0, 0.0),
                width=0.9,
                depth=0.6,
                height=1.2,
                stack_mat="wood",
                cap_mat="trim",
                pot_mat="pot",
                pots=2,
                detail=3,
                physics=use_physics,
            )
        elif helper_name == "shelf":
            kit.add_shelf_with_clutter(
                sc,
                parent=parent,
                name="sh",
                origin=(0.0, 1.0, 0.0),
                width=1.6,
                depth=0.35,
                shelf_mat="wood",
                glass_mat="glass",
                cork_mat="trim",
                bottle_mats=("pot",),
                book_mats=("iron",),
                rng=SeededRNG(9),
                physics=use_physics,
            )
        else:
            kit.add_street_lamp(
                sc,
                parent=parent,
                name="sl",
                base_center=(0.0, 0.0, 0.0),
                height=3.0,
                post_mat="iron",
                glow_mat="glow",
                physics=use_physics,
            )
        return gltf.Glb(sc.to_glb(per_part_physics=use_physics))

    for hname in ("crate", "window", "chimney", "shelf", "lamp"):
        g_phys = build_under_parent(hname, True)
        g_plain = build_under_parent(hname, False)
        assert g_phys.bounds[0] == pytest.approx(g_plain.bounds[0], abs=1e-3), hname
        assert g_phys.bounds[1] == pytest.approx(g_plain.bounds[1], abs=1e-3), hname


def test_streetscape_kit_helpers_with_and_without_physics_and_moves() -> None:
    def make_scene(use_physics: bool, translated: bool = False) -> tuple[SceneBuilder, str]:
        sc = SceneBuilder()
        for nm, col, met, rgh in (
            ("stone", "#969490", 0.0, 0.8),
            ("asphalt", "#44464a", 0.0, 0.9),
            ("iron", "#2e3136", 0.85, 0.45),
            ("red", "#b82420", 0.2, 0.28),
            ("white", "#eceae2", 0.0, 0.6),
            ("amber", "#ffbb33", 0.0, 0.25),
            ("glass", "#cfe7f0", 0.0, 0.08),
            ("wood", "#8a5a34", 0.0, 0.78),
            ("brass", "#c9a94f", 0.9, 0.3),
            ("soil", "#5a422e", 0.0, 0.95),
            ("fol", "#3c6e34", 0.0, 0.9),
            ("flw", "#d94f6d", 0.0, 0.85),
            ("water", "#4c80a8", 0.0, 0.12),
            ("slate", "#4c545e", 0.0, 0.72),
            ("rope", "#a89268", 0.0, 0.95),
        ):
            sc.define_material(MaterialSpec(nm, col, metallic=met, roughness=rgh, alpha=0.4 if nm == "glass" else 1.0))
        root = (
            sc.add_node("root", translation=(4.0, 0.0, -3.0))
            if translated
            else sc.add_part("root", mass=0.0, role="ground")
        )
        kit.add_kerb_run(
            sc,
            parent=root,
            name="kerb_s",
            start=(-3.0, 0.0, 0.0),
            end=(3.0, 0.0, 0.0),
            kerb_mat="stone",
            gutter_mat="asphalt",
            dropped=True,
            physics=use_physics,
        )
        kit.add_kerb_run(
            sc,
            parent=root,
            name="kerb_c",
            start=(3.0, 0.0, 0.0),
            end=(4.0, 0.0, 1.0),
            corner_radius=1.0,
            kerb_mat="stone",
            gutter_mat="asphalt",
            physics=use_physics,
        )
        kit.add_pavement_slab(
            sc,
            parent=root,
            name="pav",
            center=(0.0, 0.0, -1.5),
            width=4.0,
            depth=2.0,
            slab_mat="stone",
            grout_mat="asphalt",
            physics=use_physics,
        )
        for st in ("cast_iron", "stone", "timber", "bell_top"):
            kit.add_bollard(
                sc,
                parent=root,
                name=f"bol_{st}",
                base_center=(0.0, 0.0, 0.0),
                style=st,
                mat="iron",
                trim_mat="brass",
                physics=use_physics,
            )
        kit.add_chain_span(sc, root, "iron", (0.0, 0.7, 0.0), (1.5, 0.7, 0.0))
        kit.add_postbox(
            sc,
            parent=root,
            name="pb",
            base_center=(2.0, 0.0, 1.0),
            body_mat="red",
            base_mat="iron",
            trim_mat="white",
            physics=use_physics,
        )
        kit.add_phone_box(
            sc,
            parent=root,
            name="ph",
            base_center=(4.0, 0.0, 1.0),
            body_mat="red",
            glass_mat="glass",
            trim_mat="iron",
            interior_mat="white",
            physics=use_physics,
        )
        kit.add_fingerpost(
            sc,
            parent=root,
            name="fp",
            base_center=(6.0, 0.0, 1.0),
            post_mat="iron",
            arm_mat="white",
            trim_mat="iron",
            physics=use_physics,
        )
        for st in ("nameplate", "circle", "triangle", "octagon", "village_welcome"):
            kit.add_street_sign(
                sc,
                parent=root,
                name=f"ss_{st}",
                base_center=(8.0, 0.0, 1.0),
                style=st,
                post_mat="iron",
                plate_mat="white",
                border_mat="red",
                symbol_mat="iron",
                physics=use_physics,
            )
        kit.add_noticeboard(
            sc,
            parent=root,
            name="nb",
            base_center=(10.0, 0.0, 1.0),
            frame_mat="wood",
            roof_mat="slate",
            board_mat="soil",
            glass_mat="glass",
            flyer_mats=("white", "amber", "red", "flw"),
            physics=use_physics,
        )
        kit.add_a_frame_sign(
            sc,
            parent=root,
            name="af",
            base_center=(12.0, 0.0, 1.0),
            frame_mat="wood",
            board_mat="iron",
            trim_mat="brass",
            physics=use_physics,
        )
        kit.add_bus_shelter(
            sc,
            parent=root,
            name="bs",
            base_center=(16.0, 0.0, 1.0),
            frame_mat="iron",
            roof_mat="slate",
            glass_mat="glass",
            bench_mat="wood",
            sign_mat="red",
            physics=use_physics,
        )
        for st in ("cast_iron", "slatted"):
            kit.add_litter_bin(
                sc,
                parent=root,
                name=f"lb_{st}",
                base_center=(20.0, 0.0, 1.0),
                style=st,
                body_mat="iron",
                trim_mat="wood",
                physics=use_physics,
            )
        kit.add_planter_box(
            sc,
            parent=root,
            name="pl",
            base_center=(22.0, 0.0, 1.0),
            box_mat="wood",
            trim_mat="stone",
            soil_mat="soil",
            foliage_mat="fol",
            flower_mat="flw",
            physics=use_physics,
        )
        kit.add_fountain(
            sc,
            parent=root,
            name="fn",
            base_center=(26.0, 0.0, 1.0),
            stone_mat="stone",
            trim_mat="white",
            water_mat="water",
            physics=use_physics,
        )
        kit.add_bike_rack(
            sc,
            parent=root,
            name="br",
            base_center=(30.0, 0.0, 1.0),
            metal_mat="iron",
            plinth_mat="stone",
            physics=use_physics,
        )
        for st in ("picket", "iron_railing", "stone_wall", "hedge"):
            kit.add_fence_section(
                sc,
                parent=root,
                name=f"fc_{st}",
                start=(0.0, 0.0, 4.0),
                end=(3.0, 0.0, 4.0),
                style=st,
                mat="fol" if st == "hedge" else "wood",
                post_mat="stone",
                physics=use_physics,
            )
        kit.add_garden_gate(
            sc,
            parent=root,
            name="gg",
            base_center=(4.0, 0.0, 4.0),
            style="iron_railing",
            mat="iron",
            hardware_mat="brass",
            physics=use_physics,
        )
        kit.add_zebra_crossing(
            sc,
            parent=root,
            name="zc",
            center=(8.0, 0.0, 4.0),
            asphalt_mat="asphalt",
            stripe_mat="white",
            post_dark_mat="iron",
            post_light_mat="white",
            globe_mat="amber",
            physics=use_physics,
        )
        kit.add_road_drain(
            sc,
            parent=root,
            name="rd",
            center=(12.0, 0.0, 4.0),
            metal_mat="iron",
            frame_mat="stone",
            physics=use_physics,
        )
        kit.add_manhole_cover(
            sc, parent=root, name="mh", center=(14.0, 0.0, 4.0), metal_mat="iron", rim_mat="stone", physics=use_physics
        )
        kit.add_stone_bridge(
            sc,
            parent=root,
            name="sb",
            center=(20.0, 0.0, 6.0),
            stone_mat="stone",
            trim_mat="white",
            road_mat="asphalt",
            physics=use_physics,
        )
        kit.add_river_jetty(
            sc,
            parent=root,
            name="rj",
            base_center=(28.0, 0.0, 6.0),
            wood_mat="wood",
            post_mat="iron",
            rope_mat="rope",
            bell_mat="brass",
            physics=use_physics,
        )
        kit.add_picnic_table(
            sc,
            parent=root,
            name="pt",
            base_center=(0.0, 0.0, 10.0),
            wood_mat="wood",
            trim_mat="iron",
            physics=use_physics,
        )
        kit.add_village_pump(
            sc,
            parent=root,
            name="vp",
            base_center=(4.0, 0.0, 10.0),
            iron_mat="iron",
            stone_mat="stone",
            physics=use_physics,
        )
        kit.add_handcart(
            sc,
            parent=root,
            name="hc",
            base_center=(8.0, 0.0, 10.0),
            wood_mat="wood",
            iron_mat="iron",
            physics=use_physics,
        )
        kit.add_football_goal(
            sc,
            parent=root,
            name="fg",
            base_center=(12.0, 0.0, 10.0),
            post_mat="stone",
            net_mat="wood",
            physics=use_physics,
        )
        kit.add_railway_track(
            sc,
            parent=root,
            name="rt",
            start=(0.0, 0.0, 14.0),
            end=(8.0, 0.0, 14.0),
            ballast_mat="stone",
            sleeper_mat="wood",
            rail_mat="iron",
            physics=use_physics,
        )
        kit.add_duck_pond(
            sc,
            parent=root,
            name="dp",
            center=(12.0, 0.0, 15.0),
            water_mat="stone",
            edge_mat="iron",
            plant_mat="wood",
            physics=use_physics,
        )
        return sc, root

    sc_phys, _ = make_scene(True, translated=False)
    glb_phys = gltf.Glb(sc_phys.to_glb(per_part_physics=True, include_move_clip=True))
    assert PHYSICS_EXT in glb_phys.doc["extensionsUsed"]
    assert glb_phys.doc["animations"][0]["name"] == "move"
    assert len(glb_phys.doc["animations"][0]["channels"]) >= 6

    sc_tp, _ = make_scene(True, translated=True)
    sc_tf, _ = make_scene(False, translated=True)
    g_tp = gltf.Glb(sc_tp.to_glb(per_part_physics=True))
    g_tf = gltf.Glb(sc_tf.to_glb(per_part_physics=False))
    assert g_tp.bounds[0] == pytest.approx(g_tf.bounds[0], abs=1e-2)
    assert g_tp.bounds[1] == pytest.approx(g_tf.bounds[1], abs=1e-2)
