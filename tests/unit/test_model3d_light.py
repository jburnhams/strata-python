"""Lighter copies of a scene, on real shapes and drawn by the real looks."""

import gzip
import io
import os
from collections import Counter

import numpy as np
import pytest
from PIL import Image
from shapes3d import bending, box, turns, with_moves

from strata_python.model3d import gltf, looks
from strata_python.model3d.looks import draw
from strata_python.model3d.looks.light import DETAILS, LIGHT_RATE, detailed, lighter
from strata_python.model3d.looks.scene import Scene, Thing, prepare


def tube(rings: int, sides: int, radius, half: float) -> bytes:
    """A closed shape round the upright axis, `radius` wide at each height from -1 to 1 of `half`."""
    up = np.linspace(-1, 1, rings)
    round_ = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    points = np.array(
        [[radius(u) * np.cos(a), half * u, radius(u) * np.sin(a)] for u in up for a in round_]
        + [[0, -half, 0], [0, half, 0]],
        "<f4",
    )
    faces = []
    for i in range(rings - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces += [[a, a + sides, b], [b, a + sides, b + sides]]
    last = (rings - 1) * sides
    for j in range(sides):
        faces += [[last + sides, j, (j + 1) % sides], [last + sides + 1, last + (j + 1) % sides, last + j]]
    order = np.array(faces, "<u4")
    binary = points.tobytes() + order.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(points),
                "type": "VEC3",
                "min": points.min(axis=0).tolist(),
                "max": points.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5125, "count": order.size, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": points.nbytes},
            {"buffer": 0, "byteOffset": points.nbytes, "byteLength": order.nbytes},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    return gltf.join_glb(doc, binary)


def ball(radius: float = 1.0) -> bytes:
    return tube(120, 160, lambda u: radius * np.sqrt(max(1 - u * u, 1e-4)), radius)


def corners(s: Scene) -> np.ndarray:
    count = s.facts["points"]
    points = np.frombuffer(s.data, "<f4", count * 14).reshape(-1, 14)
    return points[np.frombuffer(s.data, "<u4", s.facts["corners"], count * 56)].reshape(-1, 3, 14)


def seen(s: Scene, look: str = "standard", **kwargs) -> np.ndarray:
    try:
        made = draw.Renderer()
    except draw.CannotDraw:
        if os.environ.get("STRATA_TEST_WEBGPU"):
            raise
        pytest.skip("there is no WebGPU driver here (CI installs lavapipe and sets STRATA_TEST_WEBGPU=1)")
    with Image.open(io.BytesIO(made.draw(looks.load(look), s, 160, **kwargs))) as im:
        return np.asarray(im.convert("RGBA"), float)


def test_a_lighter_scene_is_the_same_shape_in_the_same_place_with_no_holes():
    whole = prepare([Thing(ball())])
    light = lighter(whole, 0.08)
    assert light.facts["corners"] < whole.facts["corners"] / 6
    for same in ("low", "high", "camera"):
        assert light.facts[same] == whole.facts[same]
    at = corners(light)[..., :3]
    assert np.linalg.norm(at, axis=-1).min() > 0.98  # still on the ball: nothing is drawn in towards its middle
    names = {p: i for i, p in enumerate(sorted({tuple(p) for p in at.reshape(-1, 3)}))}
    sides = Counter(frozenset((names[tuple(t[i])], names[tuple(t[(i + 1) % 3])])) for t in at for i in range(3))
    assert all(n % 2 == 0 for n in sides.values())  # every side has another triangle on it
    assert np.abs(seen(light) - seen(whole)).mean() < 2


def test_a_thing_thinner_than_the_grain_is_not_lost():
    rod = prepare([Thing(tube(200, 24, lambda u: 0.004, 1))])
    light = lighter(rod, 0.05)
    assert light.facts["corners"] < rod.facts["corners"]
    assert np.abs(seen(light) - seen(rod)).mean() < 1


def test_what_is_only_close_is_not_stuck_together():
    apart = prepare([Thing(ball(), at=(-1.001, 0, 0)), Thing(ball(), at=(1.001, 0, 0))])
    across = np.sign(corners(lighter(apart, 0.06))[..., 0])
    assert (across == across[:, :1]).all()


@pytest.mark.parametrize("move", ["bend", "rise"])
def test_a_lighter_scene_still_moves(move: str):
    whole = prepare([Thing(bending()), Thing(ball(), at=(3, 0, 0))], moves=True)
    light = lighter(whole, 0.05)
    assert light.moves == whole.moves
    assert len(light.data) < len(whole.data) / 2
    assert light.bones(move, 0.3) == pytest.approx(whole.bones(move, 0.3), abs=2e-3)
    assert np.abs(seen(light, move=move, time=0.5) - seen(whole, move=move, time=0.5)).mean() < 2
    still = lighter(whole, 0.05, moves=False)
    assert still.moves == ()
    assert len(still.data) < len(light.data)


def posed(s: Scene, move: str, time: float) -> np.ndarray:
    """Where the moves put every point, worked out as `move.wgsl` does."""
    holds = np.frombuffer(s.data, "<f4", s.facts["points"] * 12, s.facts["moves"]["held"]).reshape(-1, 12)
    which = np.ascontiguousarray(holds[:, 6:8]).view("<u2").reshape(-1, 4)
    mixed = np.einsum("pb,pbij->pij", holds[:, 8:], s.bones(move, time)[which])
    return np.einsum("pij,pj->pi", mixed, np.column_stack([holds[:, :3], np.ones(len(holds))]))


def held(s: Scene) -> dict[tuple[bytes, bytes], np.ndarray]:
    """Where each point rests in its own model, by its place and the bones that hold it."""
    count = s.facts["points"]
    points = np.frombuffer(s.data, "<f4", count * 14).reshape(-1, 14)
    holds = np.frombuffer(s.data, "<f4", count * 12, s.facts["moves"]["held"]).reshape(-1, 12)
    places = (np.round(points[:, :3] * 2**13) / 2**13 + 0.0).astype("<f4")  # as a lighter scene says them
    return {(a.tobytes(), b[6:].tobytes()): b[:3] for a, b in zip(places, holds, strict=True)}


def test_things_that_touch_keep_their_own_bones():
    files = box()
    plain = gltf.pack(files["box.gltf"], files.__getitem__)
    whole = prepare([Thing(bending()), Thing(plain), Thing(bending(), at=(1, 0, 0))], moves=True)
    before, after = held(whole), held(lighter(whole, 0.001))  # nothing is that near but what touches
    assert len({place for place, _ in before}) < len(before)  # some do share a corner
    assert before.keys() == after.keys()
    for key, rest in before.items():
        assert after[key] == pytest.approx(rest, abs=1e-3)


def test_the_web_gets_medium_and_the_server_has_it_all():
    whole = prepare([Thing(bending()), Thing(ball(), at=(3, 0, 0))], moves=True)
    assert detailed(whole, "full") is whole
    medium, light = detailed(whole, "medium"), detailed(whole, "light")
    assert len(light.data) < len(medium.data) < len(whole.data)
    assert (medium.moves, light.moves) == (whole.moves, ())
    assert len(gzip.compress(medium.data)) < len(gzip.compress(whole.data))
    assert np.abs(seen(medium) - seen(whole)).mean() < 0.5
    assert list(DETAILS) == ["light", "medium", "full"]


def test_a_lighter_move_has_fewer_moments_and_ends_where_it_did():
    times = np.linspace(0, 1, 61)
    whole = prepare([Thing(with_moves([("rotation", times, turns(times + np.sin(times * 25)), "LINEAR")]))], moves=True)
    light = detailed(whole, "medium")
    (before,), (after,) = whole.facts["moves"]["clips"], light.facts["moves"]["clips"]
    assert after["frames"] == LIGHT_RATE + 1 < before["frames"]
    assert after["seconds"] == before["seconds"]
    for time in (0, 1 / 3, 1 - 1e-9):  # moments both keep; the last is a hair before it goes round again
        assert light.bones("move", time) == pytest.approx(whole.bones("move", time), abs=2**-12)


@pytest.mark.parametrize("detail", ["full", "medium"])
@pytest.mark.parametrize("size", [1, 1000])
def test_a_model_far_from_its_middle_or_in_millimetres_moves_as_well(detail: str, size: float):
    doc, binary = gltf.split_glb(bending())
    parts = doc["scenes"][0]["nodes"]
    # The skeleton's own space is `size` times as large and lies 400 of its sizes away.
    doc["nodes"].append({"children": parts, "scale": [1 / size] * 3, "translation": [-400, 0, 0]})
    doc["scenes"][0]["nodes"] = [len(doc["nodes"]) - 1]
    at = np.frombuffer(binary, "<f4", 72, doc["bufferViews"][0].get("byteOffset", 0)).reshape(-1, 3)
    far = ((at + np.array([400, 0, 0])) * size).astype("<f4").tobytes()
    begins = doc["bufferViews"][0].get("byteOffset", 0)
    held = detailed(
        prepare(
            [Thing(gltf.join_glb(doc, binary[:begins] + far + binary[begins + len(far) :])), Thing(bending())],
            moves=True,
        ),
        detail,
    )
    points = posed(held, "rise", 0.0)
    count = held.facts["points"]
    drawn = np.frombuffer(held.data, "<f4", count * 14).reshape(-1, 14)[:, :3]
    assert np.abs(points - drawn).max() < 2**-10


def test_a_speck_is_kept_as_it_is():
    speck = Thing(tube(5, 6, lambda u: 0.0005, 0.0005), at=(0, 3, 0))
    whole, alone = prepare([Thing(ball()), speck]), prepare([Thing(ball())])
    light = lighter(whole, 0.05)
    high = light.facts["high"][1] - 0.01
    top = [np.sort(c[(c[..., 1] > high).all(axis=1)].reshape(-1, 14), axis=0) for c in map(corners, (whole, light))]
    assert len(top[0]) == (whole.facts["corners"] - alone.facts["corners"])
    assert top[1][:, :3] == pytest.approx(top[0][:, :3], abs=2**-13)
    assert top[1] == pytest.approx(top[0], abs=2**-7)


def test_skins_are_made_to_fit_and_the_colours_stay():
    picture = io.BytesIO()
    Image.new("RGB", (600, 300), (20, 160, 60)).save(picture, "PNG")
    files = {**box(), "paint.png": picture.getvalue()}
    whole = prepare([Thing(gltf.pack(files["box.gltf"], files.__getitem__))])
    light = lighter(whole, skin_size=64)
    assert [(i["width"], i["height"]) for i in light.facts["images"].values()] == [(64, 32)]
    after, before = seen(light), seen(whole)
    inside = before[..., 3] == 255
    for way in (0, 1):  # not the points at an edge of the box, which may move by part of one
        for by in (-1, 1):
            inside &= np.abs(np.roll(before, by, axis=way) - before).max(axis=-1) < 8
    assert inside.mean() > 0.1
    assert np.abs(after - before)[inside].max() <= 2


def test_dense_sub_grain_specks_collapse_in_lighter_scene() -> None:
    # A dense (>128 tris) microscopic speck far from the ball collapses under the speck rule,
    # whereas the 60-tri speck in test_a_speck_is_kept_as_it_is stays intact.
    speck = Thing(tube(10, 12, lambda u: 0.001, 0.001), at=(0, 3, 0))
    whole = prepare([Thing(ball()), speck])
    light = lighter(whole, 0.05)
    high = light.facts["high"][1] - 0.05
    top_before = corners(whole)[(corners(whole)[..., 1] > high).all(axis=1)]
    top_after = corners(light)[(corners(light)[..., 1] > high).all(axis=1)]
    assert len(top_before) > 128
    assert len(top_after) < len(top_before) // 10
