"""Quake 2's model file (MD2): one skin, one set of triangles, and every animation frame's points written out.

Layout from the public format description (ident "IDP2", version 8). Three things an engine checks or relies on:

* limits of the original engine: 2048 points, 4096 triangles, 512 frames, a skin no taller than 480;
* a point is one byte per axis, scaled by its frame's own `scale` and `translate`, plus a normal from a fixed table;
* the original OpenGL renderer draws the "gl commands" (strips and fans), not the triangle list, so both are written.
  Each triangle is its own strip here: valid everywhere, and these models are too small for longer strips to matter.

Triangles are clockwise seen from outside. +X is forward, +Y left, +Z up."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d.anorms import ANORMS
from strata_python.model3d.gltf import Floats, ModelError

MAGIC = 0x32504449  # "IDP2"
VERSION = 8
HEADER = struct.Struct("<17i")
MAX_POINTS, MAX_TRIANGLES, MAX_FRAMES, MAX_SKIN_HEIGHT, MAX_SKINS = 2048, 4096, 512, 480, 32
NORMALS = np.array(ANORMS, np.float64)


@dataclass(frozen=True)
class Md2:
    skin_size: tuple[int, int]
    skins: tuple[str, ...]  # paths inside the game folder
    st: NDArray[np.int64]  # (n, 2): skin pixels
    faces: NDArray[np.int64]  # (m, 3) into the points
    face_st: NDArray[np.int64]  # (m, 3) into `st`
    names: tuple[str, ...]  # one per frame
    frames: Floats  # (frames, points, 3)
    normals: NDArray[np.int64]  # (frames, points): indices into ANORMS


def normal_indices(points: Floats, faces: NDArray[np.int64]) -> NDArray[np.int64]:
    """For each point of one frame, the table's nearest direction to the average of its faces', weighted by their area.
    `faces` here are clockwise from outside, as the file has them."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    out = np.cross(c - a, b - a)
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, faces[:, k], out)
    return (total @ NORMALS.T).argmax(axis=1)


def write(m: Md2) -> bytes:
    points, triangles, frames = m.frames.shape[1], len(m.faces), len(m.names)
    for what, n, most in (
        ("points", points, MAX_POINTS),
        ("triangles", triangles, MAX_TRIANGLES),
        ("frames", frames, MAX_FRAMES),
        ("skins", len(m.skins), MAX_SKINS),
    ):
        if not 0 < n <= most:
            raise ModelError(f"An MD2 holds 1 to {most} {what}; this one would have {n}.")
    width, height = m.skin_size
    if height > MAX_SKIN_HEIGHT:
        raise ModelError(f"An MD2 skin is at most {MAX_SKIN_HEIGHT} pixels tall.")
    skins = b""
    for path in m.skins:
        name = path.encode("ascii")
        if len(name) > 63:
            raise ModelError(f"The skin path {path!r} is longer than the 63 characters an MD2 holds.")
        skins += name.ljust(64, b"\0")
    st = m.st.astype("<i2").tobytes()
    tris = np.hstack([m.faces, m.face_st]).astype("<u2").tobytes()
    body = bytearray()
    for name, frame, normals in zip(m.names, m.frames, m.normals, strict=True):
        low = frame.min(axis=0)
        scale = (frame.max(axis=0) - low) / 255
        scale[scale == 0] = 1.0
        packed = np.empty((points, 4), np.uint8)
        packed[:, :3] = np.clip(np.rint((frame - low) / scale), 0, 255)
        packed[:, 3] = normals
        body += struct.pack("<6f16s", *scale, *low, name.encode("ascii")[:15]) + packed.tobytes()
    commands = bytearray()
    faces: list[list[int]] = m.faces.tolist()
    face_st: list[list[int]] = m.face_st.tolist()
    texels: list[list[int]] = m.st.tolist()
    for face, corners in zip(faces, face_st, strict=True):
        commands += struct.pack("<i", 3)
        for point, corner in zip(face, corners, strict=True):
            s, t = texels[corner]
            commands += struct.pack("<ffi", (s + 0.5) / width, (t + 0.5) / height, point)
    commands += struct.pack("<i", 0)
    parts: Sequence[bytes] = (skins, st, tris, bytes(body), bytes(commands))
    offsets = [HEADER.size]
    for part in parts:
        offsets.append(offsets[-1] + len(part))
    head = HEADER.pack(
        MAGIC,
        VERSION,
        width,
        height,
        40 + points * 4,
        len(m.skins),
        points,
        len(m.st),
        triangles,
        len(commands) // 4,
        frames,
        *offsets[:5],
        offsets[5],
    )
    return head + b"".join(parts)


def read(data: bytes) -> Md2:
    """An MD2 file's contents (its gl commands aside, which say the same as the triangles)."""
    if len(data) < HEADER.size:
        raise ModelError("This is not an MD2 file.")
    magic, version, width, height, size, n_skins, n_xyz, n_st, n_tris, _, n_frames, *at = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION:
        raise ModelError("This is not an MD2 file.")
    o_skins, o_st, o_tris, o_frames, _, end = at
    counts = (n_skins, n_xyz, n_st, n_tris, n_frames)
    if (
        min(counts) < 0
        or n_xyz == 0
        or n_frames == 0
        or size != 40 + n_xyz * 4
        or end > len(data)
        or o_skins + n_skins * 64 > end
        or o_st + n_st * 4 > end
        or o_tris + n_tris * 12 > end
        or o_frames + n_frames * size > end
        or min(o_skins, o_st, o_tris, o_frames) < 0
    ):
        raise ModelError("The MD2 file is damaged.")
    skins = tuple(
        data[o_skins + 64 * i : o_skins + 64 * i + 64].split(b"\0")[0].decode("latin-1") for i in range(n_skins)
    )
    st = np.frombuffer(data, "<i2", n_st * 2, o_st).reshape(-1, 2).astype(np.int64)
    tris = np.frombuffer(data, "<u2", n_tris * 6, o_tris).reshape(-1, 6).astype(np.int64)
    names: list[str] = []
    frames = np.empty((n_frames, n_xyz, 3))
    normals = np.empty((n_frames, n_xyz), np.int64)
    for i in range(n_frames):
        start = o_frames + i * size
        *numbers, name = struct.unpack_from("<6f16s", data, start)
        packed = np.frombuffer(data, np.uint8, n_xyz * 4, start + 40).reshape(-1, 4)
        frames[i] = packed[:, :3] * np.array(numbers[:3]) + np.array(numbers[3:])
        normals[i] = packed[:, 3]
        names.append(name.split(b"\0")[0].decode("latin-1"))
    return Md2((width, height), skins, st, tris[:, :3], tris[:, 3:], tuple(names), frames, normals)
