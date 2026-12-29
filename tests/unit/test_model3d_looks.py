"""The looks, drawn for real on whatever WebGPU the machine has. CI's Linux jobs install Mesa's software driver (lavapipe)
and set STRATA_TEST_WEBGPU=1, so a missing driver fails there; elsewhere the drawing tests skip and say why."""

import io
import json
import os
import subprocess
import sys
import tracemalloc
from dataclasses import fields

import numpy as np
import pytest
from PIL import Image
from shapes3d import bending, box

from strata_python.model3d import gltf, looks
from strata_python.model3d.looks import draw, scene


def glb(change=lambda doc: None, colour=(200, 40, 40)) -> bytes:
    files = box(colour=colour)
    doc, binary = gltf.split_glb(gltf.pack(files["box.gltf"], files.__getitem__))
    change(doc)
    return gltf.join_glb(doc, binary)


@pytest.fixture(scope="module")
def renderer() -> draw.Renderer:
    try:
        return draw.Renderer()
    except draw.CannotDraw:
        if os.environ.get("STRATA_TEST_WEBGPU"):
            raise
        pytest.skip("there is no WebGPU driver here (CI installs lavapipe and sets STRATA_TEST_WEBGPU=1)")


# ---- the looks as data


def test_every_look_is_whole_and_credited():
    assert looks.names()[0] == "standard"
    for name in looks.names():
        look = looks.load(name)
        assert (look.name, bool(look.title and look.about)) == (name, True)
        assert look.collection in looks.COLLECTIONS
        assert (look.credit is None) == (look.collection == "Ours")
        assert look.over is None or looks.load(look.over).shape
    notices = (looks.DATA / "LICENCES.txt").read_text(encoding="utf-8")
    for name in looks.names():
        credit = looks.load(name).credit
        assert credit is None or credit.source in notices


def test_only_the_looks_own_files_are_handed_out():
    assert json.loads(looks.text("lamplit.json"))["title"] == "Lamplit"
    for file in ("nothing.json", "../__init__.py", "LICENCES.txt"):
        with pytest.raises(KeyError):
            looks.text(file)


def test_the_bundle_is_every_file_a_look_or_a_move_needs():
    files = json.loads(looks.bundle())
    needed = {f for n in looks.names() for f in (f"{n}.json", *looks.load(n).shader)} | {"move.wgsl"}
    assert needed <= files.keys()
    assert all(body == looks.text(name) for name, body in files.items())


def test_a_look_takes_other_numbers_but_only_ones_it_has():
    look = looks.load("lamplit").having({"brush": 7, "ink": (0, 0, 1)})
    assert "const brush = 7.0;\nconst" in look.code()
    assert "const ink = vec3f(0.0, 0.0, 1.0);" in look.code()
    assert "const brush = 7.0;" in look.having({"brush": (7.0,)}).code()  # WGSL has no list of one
    assert looks.load("lamplit").numbers["brush"] != 7
    with pytest.raises(ValueError, match="no number called sparkle"):
        look.having({"sparkle": 1})
    with pytest.raises(ValueError, match="ink of Lamplit takes 3"):
        look.having({"ink": 1})


# ---- a scene


def test_a_scene_keeps_its_things_moves_only_when_asked():
    thing = scene.Thing(bending())
    still, moving = scene.prepare([thing]), scene.prepare([thing], moves=True)
    assert (still.moves, moving.moves) == ((), ("bend", "rise"))
    assert "moves" not in still.facts
    assert "moves" not in scene.prepare([scene.Thing(glb())], moves=True).facts  # nothing there can move
    assert scene.prepare([thing], moves=["rise"]).moves == ("rise",)
    with pytest.raises(ValueError, match="Nothing here has a move called dance"):
        scene.prepare([thing], moves=["rise", "dance"])
    with pytest.raises(ValueError, match="Nothing here has a move called bend"):
        still.bones("bend", 0)


def test_a_move_goes_round_and_only_those_who_have_it_make_it():
    s = scene.prepare([scene.Thing(bending()), scene.Thing(glb(), at=(3, 0, 0))], moves=True)
    assert s.facts["moves"]["bones"] == 1 + 6 + 1  # one that stays put for the slabs, and each thing's
    assert s.bones("bend", 0.25) == pytest.approx(s.bones("bend", 3.25), abs=1e-6)
    changed = np.abs(s.bones("bend", 0.5) - s.bones("bend", 0)).max(axis=(1, 2)) > 0.01
    assert np.flatnonzero(changed).tolist() == [3]  # the one bone that bends it


def test_a_scene_fits_the_ball_and_says_where_everything_is():
    s = scene.prepare([scene.Thing(glb(), at=(5, 0, 0), tall=2, turn=30), scene.Thing(glb(), at=(0, 1, 0), tall=1)])
    f = s.facts
    assert [p["count"] for p in f["parts"]] == [36, 36]
    assert len(f["images"]) == 1  # one model's skin is kept once
    points = np.frombuffer(s.data[: f["points"] * 56], "<f4").reshape(-1, scene.STRIDE)
    assert np.linalg.norm(points[:, :3], axis=1).max() == pytest.approx(1, abs=2**-14)
    order = np.frombuffer(s.data[f["points"] * 56 :][: f["corners"] * 4], "<u4")
    assert order.max() == f["points"] - 1
    skin = f["images"]["0"]
    assert skin["at"] + 4 * skin["width"] * skin["height"] == len(s.data)
    assert json.loads(s.json()) == f


def test_slabs_are_left_out_of_the_frame_unless_asked():
    floor = scene.Slab((-9, -1, -9), (9, 0, 9), (0.2, 0.1, 0.05))
    near = scene.prepare([scene.Thing(glb(), tall=1)], [floor])
    far = scene.prepare([scene.Thing(glb(), tall=1)], [floor], fit_slabs=True)
    assert near.facts["high"][1] > 0.4 > 0.1 > far.facts["high"][1]
    assert near.facts["parts"][1]["colour"] == [0.2, 0.1, 0.05, 1]


def test_things_that_are_left_room_for_are_not_drawn():
    small, big = scene.Thing(glb(), tall=1), scene.Thing(glb(), tall=3)
    alone, roomy = scene.prepare([small]), scene.prepare([small], fit=[big, small])
    assert roomy.facts["corners"] == alone.facts["corners"]
    assert len(roomy.facts["images"]) == 1

    def height(s):
        points = np.frombuffer(s.data[: s.facts["points"] * 56], "<f4").reshape(-1, scene.STRIDE)
        return np.ptp(points[:, 1])

    assert height(roomy) == pytest.approx(height(alone) / 3, abs=2**-14)


def test_a_crease_stays_sharp_and_a_curve_is_smoothed():
    def fold(degrees):
        a = np.radians(degrees)
        flat = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        return np.array([flat, [[0, 0, 0], [0, 1, 0], [-np.cos(a), 0, -np.sin(a)]]])

    shallow, sharp = scene.creased(fold(30)), scene.creased(fold(80))
    assert shallow[0, 0] == pytest.approx(shallow[1, 0])
    assert shallow[0, 1] == pytest.approx([0, 0, 1])  # only its own triangle meets there
    assert sharp[0, 0] == pytest.approx([0, 0, 1])


def test_where_a_thing_stands_does_not_change_which_corners_are_smoothed():
    a = np.radians(30)
    apart = np.array(
        [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0.1], [0, 1, 0.1], [-np.cos(a), 0, 0.1 - np.sin(a)]]], float
    )
    assert scene.creased(apart)[0, 0] == pytest.approx([0, 0, 1])
    assert scene.creased(apart + np.array([1e6, 0, 0])) == pytest.approx(scene.creased(apart), abs=1e-6)


def test_a_fan_of_thousands_round_one_point_does_not_fill_the_memory():
    round_ = np.linspace(0, 2 * np.pi, 6001)
    rim = np.stack([np.cos(round_), np.sin(round_), np.zeros(6001)], axis=1)
    fan = np.stack([np.zeros((6000, 3)), rim[:-1], rim[1:]], axis=1)
    tracemalloc.start()
    try:
        out = scene.creased(fan)
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert most < 150e6  # every pair at once is 288 MB, and grows with the square
    assert out == pytest.approx(np.broadcast_to([0, 0, 1], out.shape))


def test_a_texture_that_cannot_be_read_is_the_models_fault():
    def lose(doc):
        doc["images"][0].pop("bufferView")

    with pytest.raises(gltf.ModelError, match="texture"):
        scene.prepare([scene.Thing(glb(lose))])


def test_what_cannot_be_put_in_a_scene_says_so():
    with pytest.raises(ValueError, match="nothing to draw"):
        scene.prepare([])
    with pytest.raises(ValueError, match="no move called dance"):
        scene.prepare([scene.Thing(glb(), clip="dance")])


def test_materials_say_what_is_glass_what_glows_and_what_is_cut_out():
    def change(doc):
        doc["materials"][0] |= {
            "alphaMode": "MASK",
            "alphaCutoff": 0.3,
            "emissiveFactor": [1, 0.5, 0],
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.9},
                "KHR_materials_emissive_strength": {"emissiveStrength": 2},
            },
        }

    part = scene.prepare([scene.Thing(glb(change))]).facts["parts"][0]
    assert (part["glass"], part["transmission"], part["cutoff"], part["glow"]) == (True, 0.9, 0.3, [2, 1, 0])


def painted(alpha, mode, base=1.0, across=(0, 1), wrap=10497) -> bytes:
    """The box in a skin of one alpha, or of several from left to right; each face shows the skin `across` these."""
    skin = np.full((8, 8, 4), 255, np.uint8)
    skin[..., :3] = (200, 40, 40)
    skin[..., 3] = np.repeat(np.atleast_1d(alpha), 8 // np.size(alpha))
    png = io.BytesIO()
    Image.fromarray(skin).save(png, "PNG")
    files = box()
    files["paint.png"] = png.getvalue()
    head = json.loads(files["box.gltf"])
    head["materials"][0] |= {"alphaMode": mode, "doubleSided": True}
    head["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, base]
    head["textures"][0]["sampler"] = 0
    head["samplers"] = [{"wrapS": wrap, "wrapT": wrap}]
    files["box.gltf"] = json.dumps(head).encode()
    left, right = across
    uv = np.tile(np.array([[left, 1], [right, 1], [right, 0], [left, 0]], "<f4"), (6, 1)).tobytes()
    files["box.bin"] = files["box.bin"][:288] + uv + files["box.bin"][288 + len(uv) :]
    return gltf.pack(files["box.gltf"], files.__getitem__)


def test_only_what_is_clear_somewhere_is_drawn_as_glass():
    def part(alpha, mode, base=1.0):
        p = scene.prepare([scene.Thing(painted(alpha, mode, base))]).facts["parts"][0]
        return p["glass"], p["cutoff"]

    assert part((255, 0), "BLEND") == (True, -1)
    assert part(255, "BLEND", 0.5) == (True, -1)
    assert part(255, "BLEND") == (False, 0)  # many packs mark everything BLEND
    assert part((255, 0), "OPAQUE") == (False, 0)
    assert part((255, 0), "MASK") == (False, 0.5)


def test_what_is_mixed_in_at_the_edge_of_a_skins_part_counts_as_used():
    def glass(across, wrap=10497, **how):
        glb = painted((255, 0), "BLEND", across=across, wrap=wrap)
        return scene.prepare([scene.Thing(glb)], **how).facts["parts"][0]["glass"]

    # Eight across, the right half clear: a point at a half mixes the fourth and the fifth.
    assert glass((0.1, 0.5))
    assert not glass((0.1, 0.4))
    assert glass((0.1, 0.4), skin_size=2)  # a smaller copy mixes over more of it
    # At the left edge a skin that repeats mixes in its right edge; one that is held there does not.
    assert glass((0, 0.4))
    assert not glass((0, 0.4), wrap=33071)


def test_changing_a_look_changes_no_one_elses():
    mine = looks.load("lamplit")
    mine.passes[0]["fragment"] = "nothing"
    assert looks.load("lamplit").passes[0].get("fragment") != "nothing"


# ---- drawing


def test_clear_parts_of_a_skin_are_clear_only_where_the_material_says(renderer: draw.Renderer):
    def cover(alpha, mode, base=1.0):
        s = scene.prepare([scene.Thing(painted(alpha, mode, base))])
        return (renderer.pixels(looks.load("standard"), s, 80, scene.Camera(yaw=180, pitch=0))[..., 3] > 128).mean()

    whole = cover(255, "OPAQUE")
    assert cover(0, "OPAQUE") == whole  # its alpha means nothing
    assert cover(255, "OPAQUE", 0.2) == whole
    assert cover(0, "BLEND") == cover(0, "MASK") == 0
    assert cover(255, "BLEND", 0.5) == pytest.approx(whole, abs=0.02)


def test_a_hole_in_a_skin_lets_the_lamp_through(renderer: draw.Renderer):
    slab = scene.Slab((-3, -0.1, -3), (3, 0, 3), (0.6, 0.6, 0.6))

    def floor(alpha, drawn=True):
        card = scene.Thing(painted(alpha, "MASK"), at=(0, 0.5, 0), tall=1)
        empty = scene.Thing(painted(0, "MASK"), at=(0, 0.5, 0), tall=1e-3)
        s = scene.prepare([card if drawn else empty], [slab], fit=[card])
        return renderer.pixels(looks.load("standard"), s, 120, scene.Camera(pitch=-60)).astype(int)

    bare = floor(0, drawn=False)
    assert abs(floor(0) - bare).max() <= 1
    assert abs(floor(255) - bare).max() > 50


def test_a_lamp_straight_overhead_casts_a_shadow(renderer: draw.Renderer):
    slab = scene.Slab((-3, -0.1, -3), (3, 0, 3), (0.6, 0.6, 0.6))
    s = scene.prepare([scene.Thing(glb(), at=(0, 0.5, 0), tall=1)], [slab])

    def under(way):
        look = looks.load("standard").having({"lamp_way": way})
        return renderer.pixels(look, s, 120, scene.Camera(pitch=-40)).astype(int)

    # As one a little to the side does, but for the grain of the shadow map. It was 9 and 1 with no way across the map.
    for up, near in ((1.0, 3), (-1.0, 0.5)):
        assert abs(under((0.0, up, 0.0)) - under((0.0, up, 0.03))).mean() < near


def test_the_edge_of_glass_does_not_come_in_front_of_what_hides_it(renderer: draw.Renderer):
    def clear(doc):
        doc["materials"][0]["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": 0.5}}

    wall = scene.Thing(glb(), at=(0, 0, 0.6), tall=1)
    behind = scene.Thing(glb(clear, colour=(20, 20, 250)), at=(0.1, 0.2, -0.6), tall=0.5, turn=20)
    seen_from, look = scene.Camera(yaw=180, pitch=0), looks.load("standard")
    alone = renderer.pixels(look, scene.prepare([wall], fit=[behind]), 160, seen_from).astype(int)
    both = renderer.pixels(look, scene.prepare([wall, behind]), 160, seen_from).astype(int)
    assert abs(both - alone).max() <= 2


def test_a_soft_look_is_soft_at_its_edge_and_not_dark(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb(colour=(250, 250, 250)))])
    sharp = (renderer.pixels(looks.load("standard"), s, 200)[..., 3] % 255 != 0).sum()
    for name in ("out-of-focus", "miniature", "zoom"):
        im = renderer.pixels(looks.load(name), s, 200).astype(int)
        edge = (im[..., 3] > 20) & (im[..., 3] < 235)
        assert edge.sum() > 2 * sharp, name
        assert im[edge][:, :3].min() > 40, name


def test_a_bent_look_bends_the_outline_too(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb(colour=(250, 250, 250)))])
    for name in ("bulge", "swirl", "by-the-water", "glass-ball", "glass-bricks", "ribbed-glass", "speeding-past"):
        im = renderer.pixels(looks.load(name), s, 200).astype(int)
        assert im[im[..., 3] == 255][:, :3].max(axis=1).min() > 40, name  # no black where the thing used to be


def test_colours_seen_to_one_side_are_not_cut_off_at_the_outline(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb(colour=(250, 250, 250)))])
    for name in ("colour-fringes", "glitch"):
        im = renderer.pixels(looks.load(name), s, 200).astype(int)
        there = im[im[..., 3] == 255]
        assert ((there[:, 0] > 60) & (there[:, 1:3].max(axis=1) < 5)).any(), name  # red alone, past one side
        assert ((there[:, 2] > 60) & (there[:, :2].max(axis=1) < 5)).any(), name  # and blue alone, past the other


def test_a_thin_line_is_no_darker_where_it_is_half_there(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb(colour=(250, 250, 250)))])
    look = looks.load("contour-lines").having({"softness_": 1.0})
    im = renderer.pixels(look, s, 200).astype(int)
    assert ((im[..., 3] > 20) & (im[..., 3] < 235)).sum() > 50
    plain = renderer.pixels(looks.load("standard"), s, 200).astype(int)
    for part in (im[..., 3] > 200, (im[..., 3] > 20) & (im[..., 3] < 128)):
        assert abs(im[part][:, :3] - plain[part][:, :3]).mean() < 12


def test_a_realistic_thing_throws_a_shadow_that_turns_with_it(renderer: draw.Renderer):
    s, look = scene.prepare([scene.Thing(glb())]), looks.load("realistic")

    def leans(yaw: float) -> float:
        """Which side of the middle the shadow is on: it is black and part clear."""
        im = renderer.pixels(look, s, 200, scene.Camera(yaw=yaw, pitch=-20)).astype(int)
        shadow = (im[..., 3] > 25) & (im[..., 3] < 130) & (im[..., :3].max(axis=2) < 8)
        assert shadow.sum() > 200
        return float(np.nonzero(shadow)[1].mean()) - 100

    assert leans(180) * leans(0) < 0  # seen from behind, it falls to the other side
    below = renderer.pixels(look, s, 200, scene.Camera(pitch=20)).astype(int)
    assert not ((below[..., 3] > 25) & (below[..., :3].max(axis=2) < 8)).any()  # the ground is not seen from under it
    none = renderer.pixels(look.having({"ground_shadow": 0}), s, 200).astype(int)
    assert not ((none[..., 3] > 25) & (none[..., :3].max(axis=2) < 8)).any()


def test_a_flat_thing_has_no_light_and_no_perspective(renderer: draw.Renderer):
    s, look = scene.prepare([scene.Thing(glb(colour=(200, 120, 60)))]), looks.load("flat")
    im = renderer.pixels(look, s, 300, scene.Camera(yaw=210, pitch=-25)).astype(int)
    there = im[im[..., 3] == 255][:, :3]
    paint = abs(there - (200, 120, 60)).max(axis=1) <= 1
    assert paint.mean() > 0.8  # three sides of a box, all the one colour
    assert (there[~paint].max(axis=1) < 200).all()  # and the rest is ink

    def wide(
        name: str, away: float
    ) -> int:  # a box face on: with perspective, its near side looks larger from close by
        im = renderer.pixels(looks.load(name), s, 300, scene.Camera(yaw=180, pitch=0, away=away))
        return int((im[150, :, 3] > 128).sum())

    assert abs(wide("flat", 3) / wide("flat", 6) - 2) < 0.03
    assert wide("standard", 3) / wide("standard", 6) > 2.2


def test_a_ground_shows_round_a_drawing_on_paper(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb())])
    for name in ("pencil", "woodcut", "watercolour", "blueprint"):
        r, _, b, a = renderer.pixels(looks.load(name), s, 100, ground=(0, 0, 1))[2, 2].tolist()
        assert (b > 200, r < 60, a) == (True, True, 255), name


def test_hatching_is_as_dark_at_any_size(renderer: draw.Renderer):
    s, look = scene.prepare([scene.Thing(glb())]), looks.load("crosshatch")

    def tone(size):
        im = renderer.pixels(look, s, size)
        return im[im[..., 3] == 255][:, :3].mean()

    small, middle, large = tone(90), tone(450), tone(900)
    assert small == pytest.approx(large, abs=12)
    assert middle == pytest.approx(large, abs=12)


@pytest.mark.parametrize("move", ["bend", "rise"])
def test_a_move_is_drawn_as_the_model_posed_in_it_is(renderer: draw.Renderer, move: str):
    floor = scene.Slab((-1, -0.2, -1), (6, 0, 1), (0.2, 0.3, 0.6))
    rest = scene.Thing(bending(), turn=20, at=(0, 0.5, 0), tall=2)
    there = scene.Thing(bending(), turn=20, at=(0, 0.5, 0), tall=2, clip=move, time=0.5)
    look = looks.load("standard")
    moved = renderer.pixels(look, scene.prepare([rest], [floor], fit=[there], moves=True), 200, move=move, time=0.5)
    posed = renderer.pixels(look, scene.prepare([there], [floor], fit=[rest]), 200)
    still = renderer.pixels(look, scene.prepare([rest], [floor], fit=[there]), 200)
    apart = np.abs(moved.astype(int) - posed).max(axis=2) > 12
    # A bent box has other creases than a straight one, so its shading may differ a little; where it is may not.
    assert apart.mean() < (0.05 if move == "bend" else 0.002)
    assert (np.abs(still.astype(int) - posed).max(axis=2) > 12).mean() > 0.05


def test_every_look_draws_something_of_its_own(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb())])
    seen: dict[bytes, str] = {}
    for name in looks.names():
        look = looks.load(name)
        im = renderer.pixels(look, s, 96, ground=look.ground)
        assert im.shape == (96, 96, 4)
        assert im[..., :3].std() > 1, name
        assert seen.setdefault(im.tobytes(), name) == name


def test_icing_lets_light_spread(renderer: draw.Renderer):
    class Sharp(looks.Look):
        def code(self) -> str:
            return super().code().replace("mix(c.rgb, max(c.rgb, soft), 0.4)", "c.rgb")

    icing = looks.load("icing")
    sharp = Sharp(
        **{f.name: getattr(icing, f.name) for f in fields(icing)} | {"version": icing.version + 1000}
    )  # its own pipelines
    s = scene.prepare([scene.Thing(glb())])
    soft, hard = (renderer.pixels(look, s, 96, ground=icing.ground).astype(int) for look in (icing, sharp))
    assert (soft - hard).max() > 2  # light has been lent to somewhere
    assert (soft - hard).min() >= -1  # and never taken away


def test_turn_the_day_looks_render_cutouts_and_grounds(renderer: draw.Renderer):
    # Two adjacent boxes whose shaded sRGB luminances match (red vs ~125 green), rendered at 1024px so every filter taps neighbours.
    split = scene.prepare(
        [
            scene.Thing(glb(colour=(255, 0, 0)), at=(-0.5, 0, 0), tall=1),
            scene.Thing(glb(colour=(0, 125, 0)), at=(0.5, 0, 0), tall=1),
        ],
        camera=scene.Camera(yaw=180, pitch=0),
    )
    common_ground = (0.2, 0.25, 0.35)
    seen: dict[bytes, str] = {}
    for name in ("luminous", "impressionist", "watercolour-wash"):
        assert name in looks.names()
        look = looks.load(name)
        cutout = renderer.pixels(look, split, 1024)
        assert (cutout[0, 0, 3], cutout[512, 420, 3]) == (0, 255)
        grounded = renderer.pixels(look, split, 1024, ground=common_ground)
        assert grounded[0, 0, 3] == 255
        inside = grounded[..., :3][cutout[..., 3] > 200]
        assert inside.size > 0
        assert seen.setdefault(inside.tobytes(), name) == name
        if name == "impressionist":
            # On both sides of the vertical equal-luminance seam, red and green must stay crisp rather than bleeding together.
            row = cutout[512, :, 0].astype(int) - cutout[512, :, 1].astype(int)
            red_end = int(np.where(row[350:670] > 50)[0][-1]) + 350
            green_start = int(np.where(row[350:670] < -50)[0][0]) + 350
            assert 0 < green_start - red_end <= 3
            red_px = cutout[512, red_end, :3].astype(int)
            green_px = cutout[512, green_start, :3].astype(int)
            assert red_px[0] > red_px[1] * 2
            assert green_px[1] > green_px[0] * 2
    # Single-pixel isolated covered detail in watercolour-wash must not collapse into a dark blot from empty rings.
    # Sizing each box to ~0.82px and offsetting by half a pixel lands dead-centre on a pixel across GPUs (all 8 neighbours 0).
    tiny = scene.prepare(
        [
            scene.Thing(glb(colour=(230, 180, 110)), at=(-1.0, -0.001095, 0), tall=0.0018),
            scene.Thing(glb(colour=(230, 180, 110)), at=(1.0, 0.001095, 0), tall=0.0018),
            scene.Thing(glb(colour=(230, 180, 110)), at=(0.001095, 0.001095, 0), tall=0.0018),
        ],
        camera=scene.Camera(yaw=180, pitch=0),
    )
    wash = renderer.pixels(looks.load("watercolour-wash"), tiny, 1024)
    ys, xs = np.where(wash[..., 3] > 200)
    assert len(xs) >= 1
    y, x = int(ys[0]), int(xs[0])
    neighbours = wash[y - 1 : y + 2, x - 1 : x + 2, 3].copy()
    neighbours[1, 1] = 0
    assert int(neighbours.max()) == 0
    assert float(wash[y, x, :3].mean()) > 100.0


def test_it_is_cut_out_unless_it_is_given_a_ground(renderer: draw.Renderer):
    s = scene.prepare([scene.Thing(glb())])
    with Image.open(io.BytesIO(renderer.draw(looks.load("lamplit"), s, 100))) as im:
        assert (im.size, im.mode) == ((100, 100), "RGBA")
        clear = np.asarray(im)
    assert (clear[0, 0, 3], clear[50, 50, 3]) == (0, 255)
    on_blue = renderer.pixels(looks.load("lamplit"), s, 100, ground=(0, 0, 1))
    assert on_blue[0, 0].tolist() == [0, 0, 255, 255]
    assert (on_blue[50, 50] == clear[50, 50]).all()


def test_the_camera_and_the_numbers_change_the_picture_and_nothing_else_does(renderer: draw.Renderer):
    s, look = scene.prepare([scene.Thing(glb())]), looks.load("lamplit")
    plain = renderer.pixels(look, s, 80)
    assert (renderer.pixels(look, s, 80) == plain).all()
    assert (renderer.pixels(look, s, 80, scene.Camera(yaw=150)) != plain).any()
    assert (renderer.pixels(look.having({"lamp_light": (0, 0, 0)}), s, 80) != plain).any()
    assert (renderer.pixels(look, s, 80) == plain).all()  # the changed copy did not take its place


def test_glass_shows_what_is_behind_it(renderer: draw.Renderer):
    def clear(doc):
        doc["materials"][0]["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": 1}}

    def picture(behind):
        front = scene.Thing(glb(clear), at=(0, 0, 1), tall=1)
        s = scene.prepare([front, scene.Thing(glb(colour=behind), at=(0, 0, -1), tall=1)])
        return renderer.pixels(looks.load("standard"), s, 80, scene.Camera(yaw=180, pitch=0))[40, 40].astype(int)

    red, blue = picture((220, 30, 30)), picture((30, 30, 220))
    assert red[0] - blue[0] > 20
    assert blue[2] - red[2] > 20


def test_a_size_or_a_shader_it_cannot_draw_is_reported(renderer: draw.Renderer):
    s, look = scene.prepare([scene.Thing(glb())]), looks.load("standard")
    with pytest.raises(ValueError, match="16 to 4096"):
        renderer.pixels(look, s, 5000)
    broken = looks.replace(look, shader=("common.wgsl",))
    with pytest.raises(draw.CannotDraw, match="Standard could not be drawn"):
        renderer.pixels(broken, s, 64)
    assert renderer.driver


@pytest.mark.skipif(sys.platform != "linux", reason="only Vulkan can be told to find no driver")
def test_a_machine_with_no_driver_says_so():
    # In a process of its own: the drivers are found once a process.
    code = "from strata_python.model3d.looks import draw\ntry:\n    draw.Renderer()\nexcept draw.CannotDraw as e:\n    print(e)"
    env = {
        **os.environ,
        "VK_ICD_FILENAMES": "nowhere.json",
        "VK_DRIVER_FILES": "nowhere.json",
        "WGPU_BACKEND_TYPE": "Vulkan",
    }
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, check=True)
    assert "No graphics driver here can draw a look" in done.stdout


def test_a_flat_pane_of_glass_leaves_what_is_behind_it_where_it_is(renderer: draw.Renderer):
    def clear(doc):
        doc["materials"][0]["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": 0.9}}

    pane = scene.Thing(glb(clear), at=(0, 0, 0.8), tall=1.6)
    behind = scene.Thing(glb(colour=(20, 20, 250)), at=(0, 0, -0.8), tall=0.4)
    seen_from, look = scene.Camera(yaw=150, pitch=0), looks.load("standard")

    def where_blue(things):
        s = scene.prepare(things, fit=[pane, behind])
        picture = renderer.pixels(look, s, 240, seen_from).astype(int)
        blue = (picture[..., 2] > picture[..., 0] + 30) & (picture[..., 3] > 128)
        return np.argwhere(blue).mean(axis=0)

    assert np.abs(where_blue([pane, behind]) - where_blue([behind])).max() <= 1.5
