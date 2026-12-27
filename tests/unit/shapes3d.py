"""Small real glTF files, made here so no test needs a pack: a box as a pack ships one (JSON, a .bin, a .png)."""

import io
import json
from typing import Any

import numpy as np
from PIL import Image

from strata_python.model3d import gltf

# Each face's four corners, wound anticlockwise from outside, on a box from (0,0,0) to (1,1,1).
FACES = [
    [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],  # front (+z)
    [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],  # back
    [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)],  # top
    [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],  # bottom
    [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)],  # right (+x)
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],  # left
]


def png(colour: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (2, 2), colour).save(out, "PNG")
    return out.getvalue()


def box(
    name: str = "box", node: dict[str, Any] | None = None, colour: tuple[int, int, int] = (200, 40, 40)
) -> dict[str, bytes]:
    """The files of a box one unit each way, 12 triangles: `<name>.gltf`, `<name>.bin` and the shared `paint.png`."""
    points = np.array([p for face in FACES for p in face], dtype="<f4")
    uv = np.full((24, 2), 0.5, dtype="<f4")
    order = np.array([i * 4 + k for i in range(6) for k in (0, 1, 2, 0, 2, 3)], dtype="<u2")
    parts = [points.tobytes(), uv.tobytes(), order.tobytes()]
    starts = [0, len(parts[0]), len(parts[0]) + len(parts[1])]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, **(node or {})}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"uri": "paint.png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": s, "byteLength": len(p)} for s, p in zip(starts, parts, strict=True)
        ],
        "buffers": [{"uri": f"{name}.bin", "byteLength": sum(map(len, parts))}],
    }
    return {f"{name}.gltf": json.dumps(doc).encode(), f"{name}.bin": b"".join(parts), "paint.png": png(colour)}


def bending(five: bool = False) -> bytes:
    """A packed box with two bones: the lower half stands still, and the upper one (all of y = 1) tips over in "bend" and
    rises in "rise", a second each. Its second part, a mirrored and stretched box beside it, has no bones and only rises.
    With `five` all five pull the top, the first one least."""
    files = box()
    doc, binary = gltf.split_glb(gltf.pack(files["box.gltf"], files.__getitem__))
    data = bytearray(binary)

    def add(values: Any, kind: str, component: int, dtype: str) -> int:
        raw = np.asarray(values, dtype).tobytes()
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw + b"\0" * (-len(raw) % 4))
        count = len(np.asarray(values))
        view = len(doc["bufferViews"]) - 1
        doc["accessors"].append({"bufferView": view, "componentType": component, "count": count, "type": kind})
        return len(doc["accessors"]) - 1

    top = np.array([p[1] for face in FACES for p in face], float)
    which = np.stack([np.zeros(24), np.ones(24), np.full(24, 2), np.full(24, 3)], axis=1)
    pull = np.stack([1 - top, top * (0.6 if five else 1), top * (0.2 if five else 0), top * (0.15 if five else 0)], 1)
    attributes = {
        **doc["meshes"][0]["primitives"][0]["attributes"],
        "JOINTS_0": add(which, "VEC4", 5123, "<u2"),
        "WEIGHTS_0": add(pull, "VEC4", 5126, "<f4"),
    }
    if five:
        attributes["JOINTS_1"] = add(np.tile([4, 0, 0, 0], (24, 1)), "VEC4", 5123, "<u2")
        attributes["WEIGHTS_1"] = add(np.outer(top, [0.05, 0.03, 0, 0]), "VEC4", 5126, "<f4")
    bones = 5
    doc["meshes"].append({"primitives": [{**doc["meshes"][0]["primitives"][0], "attributes": attributes}]})
    doc["nodes"] = [
        {"mesh": 1, "skin": 0},
        {"mesh": 0, "translation": [4, 0, 0], "scale": [-1, 2, 1]},
        *({"name": f"bone{i}"} for i in range(bones)),
    ]
    doc["scenes"] = [{"nodes": list(range(2 + bones))}]
    doc["skins"] = [{"joints": list(range(2, 2 + bones))}]
    times = add([[0], [1]], "SCALAR", 5126, "<f4")
    half = np.sqrt(0.5)
    tip = add([[0, 0, 0, 1], [0, 0, half, half]], "VEC4", 5126, "<f4")
    rise = add([[0, 0, 0], [0, 1, 0]], "VEC3", 5126, "<f4")
    aside = add([[4, 0, 0], [4, 1, 0]], "VEC3", 5126, "<f4")
    doc["animations"] = [
        {
            "name": "bend",
            "samplers": [{"input": times, "output": tip}],
            "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}],
        },
        {
            "name": "rise",
            "samplers": [{"input": times, "output": rise}, {"input": times, "output": aside}],
            "channels": [
                {"sampler": 0, "target": {"node": 3, "path": "translation"}},
                {"sampler": 1, "target": {"node": 1, "path": "translation"}},
            ],
        },
    ]
    doc["buffers"] = [{"byteLength": len(data)}]
    return gltf.join_glb(doc, bytes(data))


def with_moves(channels: list[tuple[str, np.ndarray, np.ndarray, str]], node: int = 3) -> bytes:
    """`bending` with one move of these channels: which part, its times, its values, how to go between them."""
    doc, binary = gltf.split_glb(bending())
    doc["animations"] = [{"name": "move", "samplers": [], "channels": []}]
    for path, times, values, how in channels:
        for rows, kind in ((times.reshape(-1, 1), "SCALAR"), (values, f"VEC{values.shape[1]}")):
            data = rows.astype("<f4").tobytes()
            binary += b"\0" * (-len(binary) % 4)
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
            a = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(rows), "type": kind}
            if kind == "SCALAR":
                a.update(min=[float(rows.min())], max=[float(rows.max())])
            doc["accessors"].append(a)
            binary += data
        last, move = len(doc["accessors"]) - 1, doc["animations"][0]
        move["samplers"].append({"input": last - 1, "output": last, "interpolation": how})
        move["channels"].append({"sampler": len(move["samplers"]) - 1, "target": {"node": node, "path": path}})
    doc["buffers"] = [{"byteLength": len(binary)}]
    return gltf.join_glb(doc, binary)


def turns(angles: np.ndarray) -> np.ndarray:
    return np.stack([np.zeros_like(angles), np.zeros_like(angles), np.sin(angles / 2), np.cos(angles / 2)], axis=1)
