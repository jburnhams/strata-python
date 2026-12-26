import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from shapes3d import box

from strata_python.model3d import gltf, painted, still
from strata_python.model3d.painted import Shot

SIDE = 200


def pictures(colour=(0.5, 0.5, 0.5), split=False):
    """What Blender would write for a disc facing the viewer; `split` puts its right half behind its left."""
    down, across = np.mgrid[0:SIDE, 0:SIDE]
    disc = np.hypot(down - SIDE / 2, across - SIDE / 2) < SIDE * 0.4
    light, facing, distance = (np.zeros((SIDE, SIDE, 4), np.float32) for _ in range(3))
    light[disc] = (*colour, 1)
    facing[disc] = (0.5, 0.5, 1, 1)
    distance[disc] = (0.4, 0.4, 0.4, 1)
    if split:
        distance[disc & (across > SIDE / 2)] = (0.8, 0.8, 0.8, 1)
    return light, facing, distance


def painting(*args, **kwargs):
    with Image.open(io.BytesIO(painted.paint(*pictures(*args, **kwargs)))) as im:
        assert (im.size, im.mode) == ((SIDE, SIDE), "RGBA")
        return np.asarray(im).astype(int)


def boxed(tmp_path: Path) -> str:
    files = box()
    path = tmp_path / "box.glb"
    path.write_bytes(gltf.pack(files["box.gltf"], files.__getitem__))
    return str(path)


def rigged(tmp_path: Path, *, moving: bool = False) -> str:
    """The box on two bones: its lower corners follow the first and its upper ones the second, which `moving` flings away
    from the first moment of a move."""
    doc, binary = gltf.split_glb(Path(boxed(tmp_path)).read_bytes())
    primitive = doc["meshes"][0]["primitives"][0]
    where = doc["accessors"][primitive["attributes"]["POSITION"]]
    view = doc["bufferViews"][where["bufferView"]]
    start = view.get("byteOffset", 0) + where.get("byteOffset", 0)
    corners = np.frombuffer(binary, np.float32, where["count"] * 3, start).reshape(-1, 3)
    upper = corners[:, 1] > corners[:, 1].mean()
    joints = np.zeros((len(corners), 4), np.uint8)
    joints[:, 0] = upper
    weights = np.tile(np.array([1, 0, 0, 0], np.float32), (len(corners), 1))
    for name, values, kind in (("JOINTS_0", joints, 5121), ("WEIGHTS_0", weights, 5126)):
        binary += b"\0" * (-len(binary) % 4)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
        doc["accessors"].append(
            {"bufferView": len(doc["bufferViews"]) - 1, "componentType": kind, "count": len(corners), "type": "VEC4"}
        )
        primitive["attributes"][name] = len(doc["accessors"]) - 1
        binary += values.tobytes()
    doc["nodes"] = [{"mesh": 0, "skin": 0}, {"name": "low", "children": [2]}, {"name": "high"}]
    doc["skins"] = [{"joints": [1, 2]}]
    doc["scenes"][0]["nodes"] = [0, 1]
    if moving:
        for values, kind in ((np.array([0, 1], np.float32), "SCALAR"), (np.full((2, 3), 3, np.float32), "VEC3")):
            binary += b"\0" * (-len(binary) % 4)
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
            view = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": 2, "type": kind}
            doc["accessors"].append({**view, "min": [0], "max": [1]} if kind == "SCALAR" else view)
            binary += values.tobytes()
        last = len(doc["accessors"]) - 1
        channel = {"sampler": 0, "target": {"node": 2, "path": "translation"}}
        doc["animations"] = [{"name": "leap", "channels": [channel], "samplers": [{"input": last - 1, "output": last}]}]
    path = tmp_path / f"rigged-{moving}.glb"
    path.write_bytes(gltf.join_glb(doc, binary))
    return str(path)


def test_the_ground_stays_clear_and_the_outline_is_dark():
    im = painting()
    assert im[2, 2].tolist() == [0, 0, 0, 0]
    assert im[SIDE // 2, SIDE // 2, 3] == 255
    assert im[SIDE // 2, SIDE // 10 + 1, :3].max() < 60 < im[SIDE // 2, SIDE // 2, :3].max()


def test_grey_turns_to_the_rooms_warm_paint_and_blue_stays_blue():
    grey, blue = painting()[SIDE // 2, SIDE // 2], painting(colour=(0.1, 0.3, 0.8))[SIDE // 2, SIDE // 2]
    assert grey[0] > grey[1] > grey[2]
    assert blue[2] > 2 * blue[0]


def test_the_lamp_is_up_on_the_left():
    im = painting()[..., :3].sum(axis=2)
    assert im[70, 70] > im[SIDE // 2, SIDE // 2] > im[130, 130]


def test_moonlight_runs_down_the_right_side_only():
    im = painting()
    cold = im[..., 2] - im[..., 0]
    middle = slice(SIDE // 2 - 10, SIDE // 2 + 10)
    assert cold[middle, SIDE // 2 + 40 :].max() > 40
    assert cold[middle, : SIDE // 2].max() <= 0


def test_a_part_in_front_of_another_gets_a_line_between():
    # The step in distance is all that differs, so any difference in the middle is the line.
    whole, split = painting(), painting(split=True)
    row = slice(SIDE // 2 - 5, SIDE // 2 + 5)
    middle = slice(SIDE // 2 - 3, SIDE // 2 + 4)
    assert split[row, middle, :3].min() < whole[row, middle, :3].min() - 20


def test_nothing_to_see_paints_an_empty_picture():
    empty = np.zeros((32, 32, 4), np.float32)
    with Image.open(io.BytesIO(painted.paint(empty, empty, empty))) as im:
        assert im.getextrema() == ((0, 0),) * 4


def test_the_same_pictures_give_the_same_painting():
    assert painted.paint(*pictures()) == painted.paint(*pictures())


def test_without_blender_it_says_what_it_needs():
    with pytest.raises(ValueError, match="need Blender"):
        painted.draw("box.glb", "")


def test_no_shots_need_no_blender_run():
    assert painted.draw("box.glb", "no-such-python", shots=[]) == []


def test_a_python_without_bpy_is_reported(tmp_path: Path):
    with pytest.raises(ValueError, match=r"did not draw the pictures: .*bpy"):
        painted.draw(boxed(tmp_path), sys.executable)


def test_every_shot_is_asked_for_in_one_run_and_painted(monkeypatch: pytest.MonkeyPatch):
    asked = []

    def blender(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:  # Blender is the true external
        job = json.loads(Path(command[2]).read_text(encoding="utf-8"))
        asked.append(job)
        for n in range(len(job["shots"])):
            for name, picture in zip(("light", "facing", "distance"), pictures(), strict=True):
                sixteen = (picture * 65535).astype(np.uint16)
                cv2.imwrite(f"{job['folder']}/{n}-{name}.png", cv2.cvtColor(sixteen, cv2.COLOR_RGBA2BGRA))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", blender)
    made = painted.draw(
        "goat.glb", "python", SIDE, still.camera(180, 0), [Shot(), Shot("walk", 0.5)], [Shot("jump", 1)]
    )
    assert len(made) == 2
    with Image.open(io.BytesIO(made[1])) as im:
        assert np.abs(np.asarray(im).astype(int) - painting()).max() <= 2  # red is still red, through the files
    (job,) = asked
    assert job["shots"] == [{"action": None, "at": 0.0}, {"action": "walk", "at": 0.5}]
    assert job["fit"] == [{"action": "jump", "at": 1}]
    assert job["size"] == SIDE
    assert np.allclose(job["forward"], still.camera(180, 0)[2])


def test_layers_number_the_bones_and_leave_no_soft_edge_without_one(monkeypatch: pytest.MonkeyPatch):
    light, facing, distance = pictures()
    middle = SIDE // 2
    bone = np.zeros_like(light)
    bone[light[..., 3] > 0] = (2 / 255, 2 / 255, 2 / 255, 1)
    edge = int(np.argmax(light[middle, :, 3] > 0)) - 1
    light[middle - 5 : middle + 5, edge] = (0.5, 0.5, 0.5, 0.2)  # a soft point just past where the bones stop

    def blender(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        job = json.loads(Path(command[2]).read_text(encoding="utf-8"))
        assert job["bones"]
        for name, picture in {"light": light, "facing": facing, "distance": distance, "bone": bone}.items():
            sixteen = (picture * 65535 + 0.5).astype(np.uint16)
            cv2.imwrite(f"{job['folder']}/0-{name}.png", cv2.cvtColor(sixteen, cv2.COLOR_RGBA2BGRA))
        Path(job["folder"], "bones.json").write_text('["hips", "ear"]', encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", blender)
    made = painted.layers("goat.glb", "python", SIDE)
    assert made.bones == ["hips", "ear"]
    (shot,) = made.shots
    with Image.open(io.BytesIO(shot.bones)) as im:
        assert im.mode == "L"
        numbers = np.asarray(im)
    assert numbers[middle, edge - 1 : edge + 2].tolist() == [0, 2, 2]
    assert set(np.unique(numbers)) == {0, 2}
    with Image.open(io.BytesIO(shot.facing)) as im:
        assert im.getpixel((middle, middle)) == (128, 128, 255)
        assert im.getpixel((0, 0)) == (0, 0, 0)


def test_layers_of_no_shots_need_no_blender_run():
    assert painted.layers("goat.glb", "no-such-python", shots=[]) == painted.Drawn([], [])


def test_a_blender_that_takes_too_long_is_reported(monkeypatch: pytest.MonkeyPatch):
    def stuck(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 720)

    monkeypatch.setattr(subprocess, "run", stuck)
    with pytest.raises(ValueError, match="within 12 minutes"):
        painted.draw("box.glb", "python-with-bpy")


def test_a_picture_that_cannot_be_read_is_reported(monkeypatch: pytest.MonkeyPatch):
    def half_written(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        folder = json.loads(Path(command[2]).read_text(encoding="utf-8"))["folder"]
        for name in ("light", "facing", "distance"):
            Path(folder, f"0-{name}.png").write_bytes(b"")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", half_written)
    with pytest.raises(ValueError, match="cannot be read"):
        painted.draw("box.glb", "python-with-bpy")


@pytest.mark.skipif(not os.environ.get("BLENDER_PYTHON"), reason="needs Blender; set BLENDER_PYTHON to run it")
def test_blender_draws_it_and_says_which_moves_there_are(tmp_path: Path):
    python, model = os.environ["BLENDER_PYTHON"], boxed(tmp_path)
    (made,) = painted.draw(model, python, 64)
    with Image.open(io.BytesIO(made)) as im:
        assert (im.size, im.getpixel((0, 0))) == ((64, 64), (0, 0, 0, 0))
        assert im.getchannel("A").getextrema() == (0, 255)
    with pytest.raises(ValueError, match="no move called 'dance'"):
        painted.draw(model, python, 64, shots=[Shot("dance")])


@pytest.mark.skipif(not os.environ.get("BLENDER_PYTHON"), reason="needs Blender; set BLENDER_PYTHON to run it")
def test_blender_draws_two_things_made_of_one_mesh(tmp_path: Path):
    doc, binary = gltf.split_glb(Path(boxed(tmp_path)).read_bytes())
    doc["nodes"] = [{"mesh": 0, "translation": [x, 0, 0]} for x in (-1.5, 1.5)]
    doc["scenes"][0]["nodes"] = [0, 1]
    path = tmp_path / "two.glb"
    path.write_bytes(gltf.join_glb(doc, binary))
    (made,) = painted.draw(str(path), os.environ["BLENDER_PYTHON"], 64, still.camera(180, 0))
    with Image.open(io.BytesIO(made)) as im:
        row = np.asarray(im)[32, :, 3] > 200
    assert np.count_nonzero(np.diff(row.astype(int)) == 1) == 2  # two boxes with a gap between


@pytest.mark.skipif(not os.environ.get("BLENDER_PYTHON"), reason="needs Blender; set BLENDER_PYTHON to run it")
def test_blender_numbers_each_point_by_the_bone_it_follows(tmp_path: Path):
    made = painted.layers(rigged(tmp_path), os.environ["BLENDER_PYTHON"], 64, still.camera(180, -30))
    assert made.bones == ["low", "high"]
    with Image.open(io.BytesIO(made.shots[0].bones)) as im:
        numbers = np.asarray(im)
    assert set(np.unique(numbers)) == {0, 1, 2}
    assert np.argwhere(numbers == 2)[:, 0].mean() < np.argwhere(numbers == 1)[:, 0].mean()  # high is drawn higher


@pytest.mark.skipif(not os.environ.get("BLENDER_PYTHON"), reason="needs Blender; set BLENDER_PYTHON to run it")
def test_blender_draws_a_model_with_moves_at_rest_as_if_it_had_none(tmp_path: Path):
    view = still.camera(180, -30)
    still_one, moving = (
        painted.layers(rigged(tmp_path, moving=moves), os.environ["BLENDER_PYTHON"], 64, view)
        for moves in (False, True)
    )
    with Image.open(io.BytesIO(still_one.shots[0].bones)) as a, Image.open(io.BytesIO(moving.shots[0].bones)) as b:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_a_model_without_moves_or_that_is_no_model_needs_no_copy(tmp_path: Path):
    assert painted._still_copy(boxed(tmp_path), str(tmp_path)) is None
    assert painted._still_copy("gone.glb", str(tmp_path)) is None
    copy = painted._still_copy(rigged(tmp_path, moving=True), str(tmp_path))
    assert copy is not None
    assert "animations" not in gltf.split_glb(Path(copy).read_bytes())[0]
