"""Wavefront OBJ: the model as it stands, one material and its picture. Nearly every 3D tool opens it."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import io

from PIL import Image

from strata_python.model3d.bake import bake
from strata_python.model3d.gltf import Glb


def convert(model: Glb, name: str) -> dict[str, bytes]:
    sheet = bake(model, model.surfaces, width=1024, height=1024)
    high, wide = sheet.pixels.shape[:2]
    lines = [f"mtllib {name}.mtl", f"usemtl {name}"]
    for s in model.surfaces:
        lines += [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in s.points]
    for corner in sheet.corners.reshape(-1, 2):
        lines.append(f"vt {(corner[0] + 0.5) / wide:.6g} {1 - (corner[1] + 0.5) / high:.6g}")
    start, at = 1, 1
    for s in model.surfaces:
        for face in s.faces:
            a, b, c = (int(i) + start for i in face)
            lines.append(f"f {a}/{at} {b}/{at + 1} {c}/{at + 2}")
            at += 3
        start += len(s.points)
    png = io.BytesIO()
    Image.fromarray(sheet.pixels, "RGB").save(png, "PNG")
    return {
        f"{name}.obj": ("\n".join(lines) + "\n").encode("ascii"),
        f"{name}.mtl": f"newmtl {name}\nKd 1 1 1\nmap_Kd {name}.png\n".encode("ascii"),
        f"{name}.png": png.getvalue(),
    }
