import io
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image
from shapes3d import box

from strata_python.model3d import animation, bake, gltf, md2, pcx
from strata_python.model3d.export import FORMATS, Options, export


def still(**node) -> bytes:
    files = box(node=node or None)
    return gltf.pack(files["box.gltf"], files.__getitem__)


def rigged(how: str = "LINEAR") -> bytes:
    """The box with one joint: "Walk" slides it 1 along +x, "Armature|Box_Death" turns it a quarter about x."""
    doc, binary = gltf.split_glb(still())
    binary = bytearray(binary)

    def add(values: np.ndarray, kind: str, component: int = 5126) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
        binary.extend(values.tobytes())
        accessor = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": component, "type": kind}
        doc["accessors"].append({**accessor, "count": len(values)})
        return len(doc["accessors"]) - 1

    attributes = doc["meshes"][0]["primitives"][0]["attributes"]
    attributes["JOINTS_0"] = add(np.zeros((24, 4), "u1"), "VEC4", 5121)
    attributes["WEIGHTS_0"] = add(np.tile(np.array([1, 0, 0, 0], "<f4"), (24, 1)), "VEC4")
    doc["nodes"] = [{"mesh": 0, "skin": 0}, {"name": "joint"}]
    doc["scenes"][0]["nodes"] = [0, 1]
    doc["skins"] = [{"joints": [1]}]
    times = add(np.array([[0], [1]], "<f4"), "SCALAR")

    def clip(name: str, path: str, values: list[list[float]]) -> dict:
        keys = np.array(values, "<f4")
        if how == "CUBICSPLINE":
            flat = np.zeros_like(keys)
            keys = np.stack([flat, keys, flat], axis=1).reshape(-1, keys.shape[1])
        output = add(keys, f"VEC{keys.shape[1]}")
        return {
            "name": name,
            "samplers": [{"input": times, "output": output, "interpolation": how}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": path}}],
        }

    half = float(np.sqrt(0.5))
    doc["animations"] = [
        clip("Walk", "translation", [[0, 0, 0], [1, 0, 0]]),
        clip("Armature|Box_Death", "rotation", [[0, 0, 0, 1], [-half, 0, 0, -half]]),  # written the long way round
    ]
    doc["buffers"] = [{"byteLength": len(binary)}]
    return gltf.join_glb(doc, bytes(binary))


@pytest.mark.parametrize(("how", "at_half"), [("LINEAR", 0.5), ("STEP", 0.0), ("CUBICSPLINE", 0.5)])
def test_a_clip_is_sampled_at_a_time(how: str, at_half: float):
    model = gltf.Glb(rigged(how))
    assert model.clips == [("Walk", 1.0), ("Armature|Box_Death", 1.0)]
    for seconds, moved in ((-1, 0.0), (0, 0.0), (0.5, at_half), (1, 1.0), (9, 1.0)):
        points = animation.points_of(model.posed(0, seconds))
        assert points[:, 0].min() == pytest.approx(moved, abs=1e-6)


@pytest.mark.parametrize("how", ["LINEAR", "STEP", "CUBICSPLINE"])
@pytest.mark.parametrize("clip", [0, 1])
def test_many_moments_at_once_are_each_moment_alone(how: str, clip: int):
    model = gltf.Glb(rigged(how))
    when = [9.0, -1.0, 0.0, 0.3, 0.5, 1.0]  # in no order, and off both ends
    every = model.bones(clip, when)
    held = model.held()[0]
    for seconds, bones in zip(when, every, strict=True):
        assert bones == pytest.approx(model.bones(clip, [seconds])[0])
        blend = np.einsum("nk,nkij->nij", held.weights, bones[held.bones])
        points = np.einsum("nij,nj->ni", blend[:, :3, :3], held.points) + blend[:, :3, 3]
        assert points == pytest.approx(model.posed(clip, seconds)[0].points)


def test_a_turn_goes_the_short_way():
    points = animation.points_of(gltf.Glb(rigged()).posed(1, 0.5))
    # half of a quarter turn about x: the corner (y=0, z=1) is at 45 degrees below the floor
    assert points[:, 1].min() == pytest.approx(-np.sqrt(0.5), abs=1e-3)


def test_a_player_has_every_frame_the_game_asks_for_the_weapon_and_the_icon():
    out = export(rigged(), "md2", Options(name="boxer", kind="player", skin="red"))
    assert sorted(out.files) == [
        "players/boxer/red.pcx",
        "players/boxer/red.png",
        "players/boxer/red_i.pcx",
        "players/boxer/tris.md2",
        "players/boxer/weapon.md2",
    ]
    model = md2.read(out.files["players/boxer/tris.md2"])
    assert len(model.names) == 198
    assert model.names[0] == "stand01"
    assert model.names[40] == "run1"
    assert model.names[178] == "death101"
    assert model.names[197] == "death308"
    assert model.skins == ("players/boxer/red.pcx",)
    assert model.frames.shape == (198, 8, 3)  # the box's 24 corners are 8 points
    assert len(model.faces) == 12
    # stands 56 tall on the player's floor, in the middle
    assert model.frames[0].min(axis=0) == pytest.approx([-28, -28, -24], abs=0.3)
    assert model.frames[0].max(axis=0) == pytest.approx([28, 28, 32], abs=0.3)
    assert len(md2.read(out.files["players/boxer/weapon.md2"]).names) == 198
    assert Image.open(io.BytesIO(out.files["players/boxer/red_i.pcx"])).size == (32, 32)
    assert "death from Armature|Box_Death" in " ".join(out.notes)


def test_triangles_face_outwards_and_normals_point_out():
    model = md2.read(export(still(), "md2", Options(name="box")).files["models/box/tris.md2"])
    frame = model.frames[0]
    middle = frame.mean(axis=0)
    a, b, c = (frame[model.faces[:, k]] for k in range(3))
    clockwise = np.cross(c - a, b - a)
    assert (np.einsum("ij,ij->i", clockwise, a - middle) > 0).all()
    assert (np.einsum("ij,ij->i", md2.NORMALS[model.normals[0]], frame - middle) > 0).all()


def test_the_gl_commands_say_the_same_as_the_triangles():
    data = export(still(), "md2", Options(name="box")).files["models/box/tris.md2"]
    head = md2.HEADER.unpack_from(data)
    model = md2.read(data)
    at = head[15]
    for face, corners in zip(model.faces, model.face_st, strict=True):
        assert struct.unpack_from("<i", data, at)[0] == 3
        at += 4
        for point, corner in zip(face, corners, strict=True):
            s, _, index = struct.unpack_from("<ffi", data, at)
            assert index == point
            assert s == pytest.approx((model.st[corner][0] + 0.5) / model.skin_size[0])
            at += 12
    assert struct.unpack_from("<i", data, at)[0] == 0
    assert at + 4 == head[-1] == len(data)


def test_the_skin_shows_the_models_colour():
    out = export(still(), "md2", Options(name="box"))
    skin = Image.open(io.BytesIO(out.files["models/box/skin.pcx"])).convert("RGB")
    model = md2.read(out.files["models/box/tris.md2"])
    for corner in model.st:
        assert skin.getpixel((int(corner[0]), int(corner[1]))) == pytest.approx((200, 40, 40), abs=3)
    assert any("own palette" in n for n in out.notes)


def a_palette() -> bytes:
    colours = bytearray(768)
    colours[3 * 7 : 3 * 7 + 3] = (190, 50, 50)
    colours[3 * 255 : 3 * 255 + 3] = (200, 40, 40)  # see-through: never chosen, though it is nearest
    return bytes(colours)


def test_a_given_palette_is_the_one_used_and_read_from_a_pcx_or_a_pak():
    as_pcx = pcx.write(np.zeros((2, 2), np.uint8), a_palette())
    entry = struct.pack("<56sii", b"pics/colormap.pcx", 12, len(as_pcx))
    pak = struct.pack("<4sii", b"PACK", 12 + len(as_pcx), 64) + as_pcx + entry
    for source in (as_pcx, pak):
        palette = pcx.palette_from(source)
        assert palette == a_palette()
    out = export(still(), "md2", Options(name="box", palette=a_palette()))
    skin = Image.open(io.BytesIO(out.files["models/box/skin.pcx"]))
    assert skin.getpixel((2, 2)) == 7
    assert not any("own palette" in n for n in out.notes)


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (b"nonsense", "8-bit PCX"),
        (b"PACK", "cut short"),
        (struct.pack("<4sii", b"PACK", 12, 0), "no pics/colormap.pcx"),
        (struct.pack("<4sii", b"PACK", 99, 64), "cut short"),
    ],
)
def test_a_palette_that_is_not_one_is_refused(data: bytes, why: str):
    with pytest.raises(ValueError, match=why):
        pcx.palette_from(data)


def test_a_long_run_and_a_high_index_survive_the_pcx():
    picture = np.full((3, 201), 200, np.uint8)
    picture[1, :] = np.arange(201)
    back = Image.open(io.BytesIO(pcx.write(picture, a_palette())))
    assert (np.asarray(back) == picture).all()


def like(names: tuple[str, ...]) -> bytes:
    """A stock monster's stand-in: 40 units tall from z = -8, with these frames."""
    frames = np.tile(np.array([[0, 0, -8], [0, 0, 32]], np.float64), (len(names), 1, 1))
    return md2.write(
        md2.Md2(
            (4, 4),
            ("models/monsters/infantry/skin.pcx", "models/monsters/infantry/pain.pcx"),
            np.zeros((1, 2), np.int64),
            np.array([[0, 1, 0]]),
            np.zeros((1, 3), np.int64),
            names,
            frames,
            np.zeros((len(names), 2), np.int64),
        )
    )


def test_a_monster_copies_the_frames_size_and_skin_names_of_the_one_it_replaces():
    names = ("stand01", "stand02", "walk1", "walk2", "walk3", "attak101", "duck01", "death101", "death102")
    out = export(rigged(), "md2", Options(name="infantry", kind="monster", like=like(names)))
    assert "models/monsters/infantry/pain.pcx" in out.files
    model = md2.read(out.files["models/monsters/infantry/tris.md2"])
    assert model.names == names
    assert model.skins == ("models/monsters/infantry/skin.pcx", "models/monsters/infantry/pain.pcx")
    assert model.frames[0][:, 2].min() == pytest.approx(-8, abs=0.2)
    assert np.ptp(model.frames[0][:, 2]) == pytest.approx(40, abs=0.2)
    # the walk clip moves along glTF's x, the game's y: sampled at thirds, since its last frame leads to its first
    assert [model.frames[i][:, 1].min() - model.frames[2][:, 1].min() for i in (2, 3, 4)] == pytest.approx(
        [0, 40 / 3, 80 / 3], abs=0.3
    )
    notes = " ".join(out.notes)
    assert "walk from Walk" in notes
    assert "No clip for idle, attack, crouch" in notes


def test_a_model_with_no_rig_still_attacks_hurts_and_falls():
    model = md2.read(export(still(), "md2", Options(name="box", kind="monster")).files["models/monsters/box/tris.md2"])
    assert model.frames.shape[0] == 82
    dead = model.frames[model.names.index("death16")]
    standing = model.frames[0]
    assert np.ptp(dead[:, 0]) == pytest.approx(np.ptp(standing[:, 2]), abs=0.5)  # on its back
    assert dead[:, 2].min() == pytest.approx(standing[:, 2].min(), abs=0.5)
    attack = model.frames[model.names.index("attack05")]
    assert attack[:, 0].max() > standing[:, 0].max() + 3


def test_every_action_has_a_solid_stand_in_and_crouching_is_lower():
    groups = [animation.Group(s, 3) for s in ("stand", "walk", "run", "jump", "pain", "duck", "crstnd")]
    frames, used = animation.pose(gltf.Glb(still()), groups, {})
    assert set(used.values()) == {""}
    assert np.ptp(frames[-1][:, 1]) == pytest.approx(0.65, abs=0.02)


@pytest.mark.parametrize(
    ("clips", "action", "expected"),
    [
        (["Armature|Trex_Walk", "Armature|Trex_Run"], "run", "Armature|Trex_Run"),
        (["Gallop_Jump", "Jump_toIdle"], "jump", "Jump_toIdle"),
        (["Idle_2", "Idle"], "idle", "Idle"),
        (["Gallop", "Walk"], "run", "Gallop"),
        (["Fish_Armature|Swimming_Normal"], "walk", "Fish_Armature|Swimming_Normal"),
        (["Eating"], "death", None),
    ],
)
def test_clips_are_found_by_name(clips: list[str], action: str, expected: str | None):
    found = animation.clip_for(action, clips, {})
    assert (None if found is None else clips[found]) == expected


def test_a_clip_may_be_chosen_and_a_wrong_one_is_named():
    out = export(rigged(), "md2", Options(name="box", kind="monster", clips={"attack": "Walk"}))
    assert "attack from Walk" in " ".join(out.notes)
    with pytest.raises(ValueError, match="no clip 'Fly'"):
        export(rigged(), "md2", Options(name="box", clips={"run": "Fly"}))
    with pytest.raises(ValueError, match="no action 'fly'"):
        export(rigged(), "md2", Options(name="box", clips={"fly": "Walk"}))


@pytest.mark.parametrize(
    ("format", "options", "why"),
    [
        ("fbx", Options(name="a"), "no format"),
        ("md2", Options(name="../a"), "name must be"),
        ("md2", Options(name="a", skin="A B"), "skin must be"),
        ("md2", Options(name="a", kind="boss"), "kind must be"),  # type: ignore[arg-type]
        ("md2", Options(name="a", height=0.1), "height"),
        ("md2", Options(name="a", kind="player", like=b""), "takes no model"),
        ("md2", Options(name="a", like=b"x" * 80), "not an MD2"),
    ],
)
def test_a_request_that_cannot_be_met_says_why(format: str, options: Options, why: str):
    with pytest.raises(ValueError, match=why):
        export(still(), format, options)


def test_a_damaged_md2_and_one_past_the_limits_are_refused():
    good = like(("a",))
    with pytest.raises(gltf.ModelError, match="damaged"):
        md2.read(good[:-30])
    model = md2.read(good)
    too_many = md2.Md2(
        model.skin_size, (), model.st, model.faces, model.face_st, ("a",), np.zeros((1, 2049, 3)), model.normals
    )
    with pytest.raises(gltf.ModelError, match="2048 points"):
        md2.write(too_many)


def test_an_obj_holds_the_shape_and_its_picture_and_a_zip_is_the_same_twice():
    out = export(still(), "obj", Options(name="box"))
    assert sorted(out.files) == ["box.mtl", "box.obj", "box.png"]
    lines = out.files["box.obj"].decode().splitlines()
    assert sum(line.startswith("v ") for line in lines) == 24
    assert sum(line.startswith("f ") for line in lines) == 12
    assert out.zip() == export(still(), "obj", Options(name="box")).zip()
    assert sorted(zipfile.ZipFile(io.BytesIO(out.zip())).namelist()) == sorted(out.files)
    assert export(rigged(), "obj", Options(name="box")).notes
    assert set(FORMATS) == {"md2", "obj"}


def edited(change, data: bytes | None = None) -> bytes:
    doc, binary = gltf.split_glb(data or still())
    change(doc)
    return gltf.join_glb(doc, binary)


@pytest.mark.parametrize(("clips", "expected"), [(True, 1.0), (False, 0.65)])
def test_a_crouch_frame_is_lowered_unless_a_clip_shows_it(clips: bool, expected: float):
    data = still()
    if clips:
        data = edited(lambda d: d["animations"][0].update(name="Crouch"), rigged())
    for stems in (("duck", "crstnd"), ("crstnd", "duck"), ("crouch",)):
        frames, _ = animation.pose(gltf.Glb(data), [animation.Group(s, 2) for s in stems], {})
        for frame in frames:
            assert np.ptp(frame[:, 1]) == pytest.approx(expected, abs=0.01)


def test_a_turn_keeps_an_even_speed_between_keys_far_apart():
    quarter = gltf._sample(
        np.array([0.0, 1.0]), np.array([[0, 0, 0, 1], [0, 0, 1, 0]], float), np.array([0.25]), "LINEAR", True
    )[0]
    assert 2 * np.degrees(np.arctan2(quarter[2], quarter[3])) == pytest.approx(45)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda d: d["animations"][0]["samplers"][0].update(input=999), "animation cannot be read"),
        (lambda d: d["accessors"][1].update(count=4), "geometry cannot be read"),
        (lambda d: d["bufferViews"][3].update(byteLength=4), "texture of the model"),
    ],
)
def test_a_damaged_model_is_refused_with_the_reason(change, why: str):
    with pytest.raises(gltf.ModelError, match=why):
        export(edited(change, rigged()), "md2", Options(name="box"))


@pytest.mark.parametrize(("wrap", "texel"), [(10497, 1), (33071, 3), (33648, 3)])
def test_a_texture_is_wrapped_as_its_sampler_says(wrap: int, texel: int):
    assert bake._texels(np.array([1.25]), 4, wrap)[0] == texel


def test_a_point_no_triangle_uses_does_not_set_the_size():
    data = edited(lambda d: d["accessors"][2].update(count=6))  # one face of the box: 4 of its 24 points
    model = md2.read(export(data, "md2", Options(name="box", kind="player")).files["players/box/tris.md2"])
    assert model.frames.shape[1] == 4
    assert np.ptp(model.frames[0][:, 2]) == pytest.approx(56, abs=0.3)


def test_a_model_past_the_limits_is_refused_before_it_is_posed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(md2, "MAX_TRIANGLES", 11)
    with pytest.raises(gltf.ModelError, match="this one would have 12"):
        export(still(), "md2", Options(name="box"))
    monkeypatch.setattr(md2, "MAX_TRIANGLES", 4096)
    with pytest.raises(gltf.ModelError, match="frames"):
        export(still(), "md2", Options(name="box", like=like(tuple(f"a{i}" for i in range(513)))))


def test_a_reference_skin_name_cannot_leave_the_folder():
    good = like(("a",))
    bad = good.replace(b"models/monsters/infantry/skin.pcx", b"..\\..\\..\\..\\..\\..\\..\\outside.pcx\x00")
    out = export(still(), "md2", Options(name="box", kind="monster", like=bad))
    assert "models/monsters/box/outside.pcx" in out.files
    assert not any("\\" in p or ".." in p for p in out.files)
    with pytest.raises(ValueError, match="cannot be used"):
        export(still(), "md2", Options(name="box", like=good.replace(b"infantry/skin.pcx", b"infantry/..\x00.pcx\x00")))


def test_a_far_off_unused_point_moves_nothing():
    data = edited(lambda d: d["accessors"][2].update(count=6))  # one face of the box: its other points are unused
    model = gltf.Glb(data)
    drawn = np.unique(model.surfaces[0].faces)
    frames, _ = animation.pose(model, [animation.Group("jump", 3)], {}, drawn)
    assert frames[0].shape == (4, 3)
    assert frames[1][:, 1].max() == pytest.approx(1.3, abs=0.01)


def test_an_obj_keeps_points_apart_far_from_the_origin():
    out = export(still(translation=[1e9, 0, 0]), "obj", Options(name="box"))
    xs = {line.split()[1] for line in out.files["box.obj"].decode().splitlines() if line.startswith("v ")}
    assert xs == {"1000000000", "1000000001"}
