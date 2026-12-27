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


_STREET_HELPER_CASES = [
    "kerb_run",
    "kerb_corner",
    "pavement_slab",
    "bollard",
    "postbox",
    "phone_box",
    "fingerpost",
    "street_sign",
    "noticeboard",
    "a_frame_sign",
    "bus_shelter",
    "litter_bin",
    "planter_box",
    "fountain",
    "bike_rack",
    "fence_section",
    "garden_gate",
    "zebra_crossing",
    "road_drain",
    "manhole_cover",
    "stone_bridge",
    "river_jetty",
    "picnic_table",
    "village_pump",
    "handcart",
    "football_goal",
    "railway_track",
    "duck_pond",
]


@pytest.mark.parametrize("helper_name", _STREET_HELPER_CASES)
@pytest.mark.parametrize("parent_mode", ["translated", "rotated"])
def test_each_streetscape_helper_matches_placement_under_parent_transform(helper_name: str, parent_mode: str) -> None:
    def build(use_physics: bool) -> gltf.Glb:
        sc = SceneBuilder()
        for nm, col in (
            ("stone", "#969490"),
            ("asphalt", "#44464a"),
            ("iron", "#2e3136"),
            ("red", "#b82420"),
            ("white", "#eceae2"),
            ("amber", "#ffbb33"),
            ("glass", "#cfe7f0"),
            ("wood", "#8a5a34"),
            ("brass", "#c9a94f"),
            ("soil", "#5a422e"),
            ("fol", "#3c6e34"),
            ("flw", "#d94f6d"),
            ("water", "#4c80a8"),
            ("slate", "#4c545e"),
            ("rope", "#a89268"),
        ):
            sc.define_material(MaterialSpec(nm, col, alpha=0.4 if nm == "glass" else 1.0))
        if parent_mode == "translated":
            root = sc.add_node("root", translation=(4.0, 1.0, -3.0))
        else:
            # 90-degree Y rotation quaternion: (0, sin(pi/4), 0, cos(pi/4)).
            s = 0.5**0.5
            root = sc.add_node("root", translation=(2.0, 0.5, -1.5), rotation=(0.0, s, 0.0, s))
        if helper_name == "kerb_run":
            kit.add_kerb_run(
                sc,
                parent=root,
                name="p",
                start=(-1.5, 0.0, 0.2),
                end=(1.5, 0.0, 0.2),
                kerb_mat="stone",
                gutter_mat="asphalt",
                physics=use_physics,
            )
        elif helper_name == "kerb_corner":
            kit.add_kerb_run(
                sc,
                parent=root,
                name="p",
                start=(0.0, 0.0, 0.0),
                end=(1.0, 0.0, 1.0),
                corner_radius=1.0,
                kerb_mat="stone",
                gutter_mat="asphalt",
                physics=use_physics,
            )
        elif helper_name == "pavement_slab":
            kit.add_pavement_slab(
                sc,
                parent=root,
                name="p",
                center=(0.2, 0.0, -0.4),
                width=2.0,
                depth=1.5,
                slab_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "bollard":
            kit.add_bollard(sc, parent=root, name="p", base_center=(0.3, 0.0, 0.4), mat="iron", physics=use_physics)
        elif helper_name == "postbox":
            kit.add_postbox(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                body_mat="red",
                base_mat="iron",
                trim_mat="white",
                physics=use_physics,
            )
        elif helper_name == "phone_box":
            kit.add_phone_box(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                body_mat="red",
                glass_mat="glass",
                trim_mat="iron",
                interior_mat="white",
                physics=use_physics,
            )
        elif helper_name == "fingerpost":
            kit.add_fingerpost(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                post_mat="iron",
                arm_mat="white",
                trim_mat="iron",
                physics=use_physics,
            )
        elif helper_name == "street_sign":
            kit.add_street_sign(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                style="circle",
                post_mat="iron",
                plate_mat="white",
                border_mat="red",
                symbol_mat="iron",
                physics=use_physics,
            )
        elif helper_name == "noticeboard":
            kit.add_noticeboard(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                frame_mat="wood",
                roof_mat="slate",
                board_mat="soil",
                glass_mat="glass",
                flyer_mats=("white", "amber"),
                physics=use_physics,
            )
        elif helper_name == "a_frame_sign":
            kit.add_a_frame_sign(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                frame_mat="wood",
                board_mat="iron",
                trim_mat="brass",
                physics=use_physics,
            )
        elif helper_name == "bus_shelter":
            kit.add_bus_shelter(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                frame_mat="iron",
                roof_mat="slate",
                glass_mat="glass",
                bench_mat="wood",
                sign_mat="red",
                physics=use_physics,
            )
        elif helper_name == "litter_bin":
            kit.add_litter_bin(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                body_mat="iron",
                trim_mat="wood",
                physics=use_physics,
            )
        elif helper_name == "planter_box":
            kit.add_planter_box(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                box_mat="wood",
                trim_mat="stone",
                soil_mat="soil",
                foliage_mat="fol",
                flower_mat="flw",
                physics=use_physics,
            )
        elif helper_name == "fountain":
            kit.add_fountain(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                stone_mat="stone",
                trim_mat="white",
                water_mat="water",
                physics=use_physics,
            )
        elif helper_name == "bike_rack":
            kit.add_bike_rack(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                metal_mat="iron",
                plinth_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "fence_section":
            kit.add_fence_section(
                sc,
                parent=root,
                name="p",
                start=(-1.0, 0.0, 0.2),
                end=(1.5, 0.0, 0.6),
                mat="wood",
                post_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "garden_gate":
            kit.add_garden_gate(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                mat="iron",
                hardware_mat="brass",
                physics=use_physics,
            )
        elif helper_name == "zebra_crossing":
            kit.add_zebra_crossing(
                sc,
                parent=root,
                name="p",
                center=(0.3, 0.0, 0.4),
                asphalt_mat="asphalt",
                stripe_mat="white",
                post_dark_mat="iron",
                post_light_mat="white",
                globe_mat="amber",
                physics=use_physics,
            )
        elif helper_name == "road_drain":
            kit.add_road_drain(
                sc,
                parent=root,
                name="p",
                center=(0.3, 0.0, 0.4),
                metal_mat="iron",
                frame_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "manhole_cover":
            kit.add_manhole_cover(
                sc,
                parent=root,
                name="p",
                center=(0.3, 0.0, 0.4),
                metal_mat="iron",
                rim_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "stone_bridge":
            kit.add_stone_bridge(
                sc,
                parent=root,
                name="p",
                center=(0.3, 0.0, 0.4),
                stone_mat="stone",
                trim_mat="white",
                road_mat="asphalt",
                physics=use_physics,
            )
        elif helper_name == "river_jetty":
            kit.add_river_jetty(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                wood_mat="wood",
                post_mat="iron",
                rope_mat="rope",
                bell_mat="brass",
                physics=use_physics,
            )
        elif helper_name == "picnic_table":
            kit.add_picnic_table(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                wood_mat="wood",
                trim_mat="iron",
                physics=use_physics,
            )
        elif helper_name == "village_pump":
            kit.add_village_pump(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                iron_mat="iron",
                stone_mat="stone",
                physics=use_physics,
            )
        elif helper_name == "handcart":
            kit.add_handcart(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                wood_mat="wood",
                iron_mat="iron",
                physics=use_physics,
            )
        elif helper_name == "football_goal":
            kit.add_football_goal(
                sc,
                parent=root,
                name="p",
                base_center=(0.3, 0.0, 0.4),
                post_mat="stone",
                net_mat="wood",
                physics=use_physics,
            )
        elif helper_name == "railway_track":
            kit.add_railway_track(
                sc,
                parent=root,
                name="p",
                start=(-2.0, 0.0, 0.2),
                end=(2.0, 0.0, 0.2),
                ballast_mat="stone",
                sleeper_mat="wood",
                rail_mat="iron",
                physics=use_physics,
            )
        elif helper_name == "duck_pond":
            kit.add_duck_pond(
                sc,
                parent=root,
                name="p",
                center=(0.3, 0.0, 0.4),
                water_mat="water",
                edge_mat="stone",
                plant_mat="fol",
                physics=use_physics,
            )
        return gltf.Glb(sc.to_glb(per_part_physics=use_physics))

    g_phys = build(True)
    g_plain = build(False)
    assert g_phys.bounds[0] == pytest.approx(g_plain.bounds[0], abs=1e-2)
    assert g_phys.bounds[1] == pytest.approx(g_plain.bounds[1], abs=1e-2)


def test_streetscape_geometry_regressions() -> None:
    # 1. Corner kerb arc connects both endpoints and rejects impossible spans.
    sc_kerb = SceneBuilder()
    sc_kerb.define_material(MaterialSpec("stone", "#969490"))
    root = sc_kerb.add_node("root")
    kit.add_kerb_run(
        sc_kerb,
        parent=root,
        name="arc",
        start=(0.0, 0.0, 0.0),
        end=(1.0, 0.0, 1.0),
        corner_radius=1.0,
        kerb_mat="stone",
        physics=False,
    )
    xs = [p[0] for p in sc_kerb.mesh("arc", "stone").positions]
    zs = [p[2] for p in sc_kerb.mesh("arc", "stone").positions]
    # Arc runs around center (0, 1), passing near (0, 0), (0.71, 0.29), and (1, 1) — not near (0, 1).
    assert max(xs) > 0.9
    assert max(zs) > 0.9
    assert any(x > 0.55 and z < 0.45 for x, z in zip(xs, zs, strict=True))
    with pytest.raises(ValueError, match="cannot connect"):
        kit.add_kerb_run(
            sc_kerb,
            parent=root,
            name="bad1",
            start=(0.0, 0.0, 0.0),
            end=(3.0, 0.0, 0.0),
            corner_radius=1.0,
            kerb_mat="stone",
            physics=False,
        )
    with pytest.raises(ValueError, match="cannot connect"):
        kit.add_kerb_run(
            sc_kerb,
            parent=root,
            name="bad2",
            start=(0.0, 0.0, 0.0),
            end=(0.0, 0.0, 0.0),
            corner_radius=1.0,
            kerb_mat="stone",
            physics=False,
        )

    # 2. Unbedded flagstones (grout_mat=None, detail=3) extend down to base elevation.
    sc_pav = SceneBuilder()
    sc_pav.define_material(MaterialSpec("stone", "#969490"))
    rp = sc_pav.add_node("root")
    kit.add_pavement_slab(
        sc_pav,
        parent=rp,
        name="pav",
        center=(0.0, 0.0, 0.0),
        width=2.0,
        depth=2.0,
        height=0.13,
        slab_mat="stone",
        grout_mat=None,
        detail=3,
        physics=False,
    )
    pav_ys = [p[1] for p in sc_pav.mesh("pav", "stone").positions]
    assert min(pav_ys) == pytest.approx(0.0, abs=1e-4)
    assert max(pav_ys) == pytest.approx(0.13, abs=1e-4)

    # 3. Noticeboard backing stays behind the board & flyers (no box burying the center w=0.04..0.05).
    sc_nb = SceneBuilder()
    for nm in ("frame", "roof", "board", "glass", "flyer"):
        sc_nb.define_material(MaterialSpec(nm, "#888888"))
    rn = sc_nb.add_node("root")
    kit.add_noticeboard(
        sc_nb,
        parent=rn,
        name="nb",
        base_center=(0.0, 0.0, 0.0),
        facing="pz",
        frame_mat="frame",
        roof_mat="roof",
        board_mat="board",
        glass_mat="glass",
        flyer_mats=("flyer",),
        physics=False,
    )
    frame_pos = sc_nb.mesh("nb", "frame").positions
    # Every frame vertex protruding past w=-0.02 must lie on the perimeter border, never across the board opening.
    protruding = [p for p in frame_pos if p[2] > -0.02 + 1e-4]
    assert protruding
    for p in protruding:
        on_border = abs(p[0]) >= 0.66 - 1e-3 or p[1] <= 1.12 + 1e-3 or p[1] >= 1.90 - 1e-3
        assert on_border, f"Frame vertex blocks noticeboard interior: {p}"
    # Confirm the backing sits behind the board at w in [-0.08, -0.02].
    assert any(abs(p[2] - (-0.02)) < 1e-4 for p in frame_pos)
    assert min(p[2] for p in frame_pos) == pytest.approx(-0.08, abs=1e-4)

    # 4. A-frame cross-brace has nonzero span across all four facings.
    for facing in ("px", "nx", "pz", "nz"):
        sc_af = SceneBuilder()
        for nm in ("frame", "board", "trim"):
            sc_af.define_material(MaterialSpec(nm, "#888888"))
        ra = sc_af.add_node("root")
        kit.add_a_frame_sign(
            sc_af,
            parent=ra,
            name="af",
            base_center=(0.0, 0.0, 0.0),
            facing=facing,
            frame_mat="frame",
            board_mat="board",
            trim_mat="trim",
            physics=False,
        )
        tpos = sc_af.mesh("af", "trim").positions
        span_x = max(p[0] for p in tpos) - min(p[0] for p in tpos)
        span_z = max(p[2] for p in tpos) - min(p[2] for p in tpos)
        if facing in ("px", "nx"):
            assert span_x > 0.25, facing
        else:
            assert span_z > 0.25, facing

    # 5. Sloped fence and railway track preserve endpoint elevations.
    sc_slope = SceneBuilder()
    for nm in ("wood", "stone", "iron"):
        sc_slope.define_material(MaterialSpec(nm, "#888888"))
    rs = sc_slope.add_node("root")
    kit.add_fence_section(
        sc_slope,
        parent=rs,
        name="fence",
        start=(0.0, 0.0, 0.0),
        end=(0.0, 1.0, 4.0),
        style="picket",
        mat="wood",
        post_mat="stone",
        physics=False,
    )
    f_pts = sc_slope.mesh("fence", "stone").positions
    assert max(p[1] for p in f_pts) > 2.0
    kit.add_railway_track(
        sc_slope,
        parent=rs,
        name="rail",
        start=(0.0, 0.0, 0.0),
        end=(0.0, 1.0, 4.0),
        ballast_mat="stone",
        sleeper_mat="wood",
        rail_mat="iron",
        physics=False,
    )
    r_pts = sc_slope.mesh("rail", "iron").positions
    far_ys = [p[1] for p in r_pts if p[2] > 3.5]
    assert far_ys
    assert max(far_ys) > 1.25
