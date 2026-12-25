"""Small real glTF files, made here so no test needs a pack: a box as a pack ships one (JSON, a .bin, a .png)."""

import io
import json
from typing import Any

import numpy as np
from PIL import Image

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
