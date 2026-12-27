"""What `slim` leaves out of a GLB, and that what is left looks and moves the same."""

import numpy as np
import pytest
from shapes3d import bending, box, turns, with_moves

from strata_python.model3d import gltf
from strata_python.model3d.slim import slim


def same(a: gltf.Glb, b: gltf.Glb, most: float) -> None:
    for x, y in zip(a.surfaces, b.surfaces, strict=True):
        assert np.array_equal(x.faces, y.faces)
        assert np.abs(x.points - y.points).max() <= most
    assert a.clips == b.clips
    for i, (_, seconds) in enumerate(a.clips):
        for t in np.linspace(0, seconds, 7):
            for x, y in zip(a.posed(i, t), b.posed(i, t), strict=True):
                assert np.abs(x.points - y.points).max() <= most


def test_a_moving_model_stays_as_it_was_in_a_smaller_file():
    whole = bending()
    small = slim(whole)
    assert len(small) < len(whole)
    same(gltf.Glb(whole), gltf.Glb(small), 2e-3)
    assert slim(small) == slim(small)  # the same bytes every time


def test_keys_that_say_nothing_new_go_and_the_turn_stays():
    times = np.linspace(0, 2, 61)
    steady = np.where(times < 1, times, 2 - times)  # there and back: three keys say it
    whole = with_moves(
        [
            ("rotation", times, turns(steady), "LINEAR"),
            ("scale", times, np.ones((61, 3)), "STEP"),
        ]
    )
    small = gltf.Glb(slim(whole))
    (channel,) = small.doc["animations"][0]["channels"]
    assert channel["target"]["path"] == "rotation"
    sampler = small.doc["animations"][0]["samplers"][0]
    assert small.numbers(sampler["input"])[:, 0].tolist() == [0, 1, 2]
    same(gltf.Glb(whole), small, 2e-3)


def test_a_curved_turn_keeps_the_keys_it_needs():
    times = np.linspace(0, 1, 121)
    whole = with_moves([("rotation", times, turns(np.sin(times * 6.28)), "LINEAR")])
    small = gltf.Glb(slim(whole))
    kept = small.doc["accessors"][small.doc["animations"][0]["samplers"][0]["input"]]["count"]
    assert 8 < kept < 90
    same(gltf.Glb(whole), small, 3e-3)


def test_a_move_lasts_as_long_as_it_did_though_nothing_moves_at_its_end():
    short, long = np.array([0.0, 1.0]), np.array([0.0, 3.0])
    whole = with_moves(
        [("rotation", short, turns(np.array([0.0, 1.0])), "LINEAR"), ("scale", long, np.ones((2, 3)), "LINEAR")]
    )
    assert gltf.Glb(slim(whole)).clips == [("move", 3.0)]
    still = with_moves([("scale", long, np.ones((2, 3)), "LINEAR")])
    assert gltf.Glb(slim(still)).clips == [("move", 3.0)]


def test_a_bone_held_away_from_rest_all_through_stays_there():
    whole = with_moves([("scale", np.linspace(0, 1, 30), np.full((30, 3), 1.5), "LINEAR")])
    small = gltf.Glb(slim(whole))
    assert small.doc["accessors"][small.doc["animations"][0]["samplers"][0]["output"]]["count"] == 2
    same(gltf.Glb(whole), small, 2e-3)


def test_how_hard_bones_pull_adds_up():
    small = gltf.Glb(slim(bending()))
    for m in small.doc["meshes"]:
        for p in m["primitives"]:
            if "WEIGHTS_0" not in p["attributes"]:
                continue
            pulls = small.numbers(p["attributes"]["WEIGHTS_0"])
            assert small.doc["accessors"][p["attributes"]["WEIGHTS_0"]]["componentType"] == 5121
            assert np.round(pulls.sum(axis=1) * 255).tolist() == [255] * len(pulls)


def test_pictures_and_materials_stay():
    files = box()
    whole = gltf.Glb(gltf.pack(files["box.gltf"], files.__getitem__))
    small = gltf.Glb(slim(gltf.pack(files["box.gltf"], files.__getitem__)))
    same(whole, small, 1e-4)
    assert small.doc.get("materials") == whole.doc.get("materials")
    assert [small.image(i) for i in range(len(small.doc.get("images", [])))] == [
        whole.image(i) for i in range(len(whole.doc.get("images", [])))
    ]


@pytest.mark.parametrize("where", ["nodes", "meshes"])
def test_a_file_with_arrays_an_extension_names_is_left_alone(where: str):
    doc, binary = gltf.split_glb(bending())
    doc[where][0]["extensions"] = {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 0}}}
    whole = gltf.join_glb(doc, binary)
    assert slim(whole) == whole
