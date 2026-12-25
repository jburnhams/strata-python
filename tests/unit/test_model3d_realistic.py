import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from shapes3d import box

from strata_python.model3d import gltf, realistic


def boxed(tmp_path: Path) -> str:
    files = box()
    path = tmp_path / "box.glb"
    path.write_bytes(gltf.pack(files["box.gltf"], files.__getitem__))
    return str(path)


def test_without_blender_it_says_what_it_needs():
    with pytest.raises(ValueError, match="need Blender"):
        realistic.draw("box.glb", "")


def test_a_python_without_bpy_is_reported(tmp_path: Path):
    with pytest.raises(ValueError, match="did not draw"):
        realistic.draw(boxed(tmp_path), sys.executable)


def test_the_picture_blender_wrote_is_returned_without_its_veil(monkeypatch: pytest.MonkeyPatch):
    def blender(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:  # Blender is the true external
        veil, shadow, paint = (0, 0, 0, 12), (0, 0, 0, 200), (200, 40, 40, 255)
        im = Image.new("RGBA", (3, 1))
        for x, pixel in enumerate((veil, shadow, paint)):
            im.putpixel((x, 0), pixel)
        im.save(command[3], "PNG")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", blender)
    with Image.open(io.BytesIO(realistic.draw("box.glb", "python-with-bpy"))) as im:
        alphas = [im.getpixel((x, 0))[3] for x in range(3)]  # pyright: ignore[reportOptionalSubscript,reportIndexIssue]
    assert alphas == [0, 193, 255]


def test_a_blender_that_takes_too_long_is_reported(monkeypatch: pytest.MonkeyPatch):
    def stuck(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 600)

    monkeypatch.setattr(subprocess, "run", stuck)
    with pytest.raises(ValueError, match="within ten minutes"):
        realistic.draw("box.glb", "python-with-bpy")


@pytest.mark.skipif(not os.environ.get("BLENDER_PYTHON"), reason="needs Blender; set BLENDER_PYTHON to run it")
def test_blender_draws_it(tmp_path: Path):
    assert realistic.draw(boxed(tmp_path), os.environ["BLENDER_PYTHON"], 64)[:4] == b"\x89PNG"
