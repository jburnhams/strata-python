"""Reading and packing glTF 2.0: the master format every strata app keeps a 3D model in.

A model's master is a single GLB: JSON, geometry and pictures in one file, so one hash names all of it and a browser
gets it in one request. Packs often ship the other form (a `.gltf` beside a `.bin` and a shared texture), so `pack`
folds those in. `Glb` then reads what the library records (triangles, real size) and what `thumbs` draws.

Written here rather than taken from a library because the whole need is this file: numpy reads the arrays, and the
format's own validator is not a Python package. `Glb.posed` samples an animation clip, which is what a format that
stores frames rather than a skeleton is made from (`quake2`). Two limits, checked on the way in instead of failing in a viewer
later: no compressed geometry or textures (`UNREADABLE`), and no reference to a file on another host."""

import base64
import json
import struct
import urllib.parse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

Json = dict[str, Any]
Floats = NDArray[np.float64]
_Channel = tuple[int, str, Floats, Floats, str]  # node, what of it, when, its values, how to go between them
Read = Callable[[str], bytes]  # a file beside the model, by its relative path

MAGIC = 0x46546C67
JSON_CHUNK, BIN_CHUNK = 0x4E4F534A, 0x004E4942
TRIANGLES = 4
REPEAT, CLAMP, MIRRORED = 10497, 33071, 33648  # how a sampler treats a coordinate past the edge
# Extensions that change how the bytes are read. A file that needs one would show nothing in strata-react's viewer,
# which ships no decoder for them; one that merely offers them still reads.
UNREADABLE = frozenset(
    {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_basisu", "KHR_mesh_quantization"}
)
COMPONENTS: dict[int, str] = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class ModelError(ValueError):
    """A file the library cannot keep; the sentence says why (a ValueError, so the server answers 400)."""


# ---- one file ----------------------------------------------------------------------------------------------------------


def split_glb(data: bytes) -> tuple[Json, bytes]:
    """A GLB's JSON and its binary chunk (empty when it has none)."""
    if len(data) < 20 or struct.unpack_from("<I", data)[0] != MAGIC:
        raise ModelError("This is not a GLB file.")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ModelError(f"This is glTF {version}; the library keeps glTF 2.0.")
    if length > len(data):
        raise ModelError("The GLB file is cut short.")
    doc: Json | None = None
    binary = b""
    at = 12
    while at + 8 <= length:
        size, kind = struct.unpack_from("<II", data, at)
        if at + 8 + size > length:
            raise ModelError("The GLB file is cut short.")
        chunk = data[at + 8 : at + 8 + size]
        if kind == JSON_CHUNK and doc is None:
            doc = _json(chunk)
        elif kind == BIN_CHUNK and not binary:
            binary = chunk
        at += 8 + size
    if doc is None:
        raise ModelError("The GLB file has no glTF inside.")
    return doc, binary


def _json(data: bytes) -> Json:
    try:
        doc = json.loads(data)
    except ValueError as e:
        raise ModelError("The model's JSON cannot be read.") from e
    if not isinstance(doc, dict):
        raise ModelError("The model's JSON cannot be read.")
    return cast(Json, doc)


def join_glb(doc: Json, binary: bytes) -> bytes:
    """A GLB of `doc` and `binary`. Compact JSON in the document's own order, so the same input gives the same bytes."""
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = struct.pack("<II", len(text), JSON_CHUNK) + text
    if binary:
        chunks += struct.pack("<II", len(binary), BIN_CHUNK) + binary
    return struct.pack("<III", MAGIC, 2, 12 + len(chunks)) + chunks


def _resource(uri: str, read: Read) -> bytes:
    if uri.startswith("data:"):
        head, _, body = uri.partition(",")
        return base64.b64decode(body) if head.endswith(";base64") else urllib.parse.unquote_to_bytes(body)
    parts = urllib.parse.urlsplit(uri)
    path = urllib.parse.unquote(parts.path)
    # A model is data from elsewhere: it may name a file beside it, never another host or a folder above.
    if (
        parts.scheme
        or parts.netloc
        or "://" in path
        or ":" in path
        or path.startswith("/")
        or "\\" in path
        or ".." in path.split("/")
    ):
        raise ModelError(f"The model refers to {uri!r}, which is not a file beside it.")
    return read(path)


def pack(data: bytes, read: Read) -> bytes:
    """One self-contained GLB from a `.glb` or `.gltf`'s bytes; `read` gives the files beside it."""
    is_glb = data[:4] == b"glTF"
    doc, own = split_glb(data) if is_glb else (_json(data), b"")
    buffers: list[Json] = doc.get("buffers", [])
    images: list[Json] = doc.get("images", [])
    if is_glb and len(buffers) <= 1 and not any("uri" in x for x in [*buffers, *images]):
        return data  # already one file: kept byte for byte, so its hash is the publisher's
    binary = bytearray()
    starts: list[int] = []
    for b in buffers:
        binary += b"\0" * (-len(binary) % 4)
        starts.append(len(binary))
        binary += (_resource(b["uri"], read) if "uri" in b else own)[: b["byteLength"]]
    views: list[Json] = doc.setdefault("bufferViews", [])
    for v in views:
        v["byteOffset"] = starts[v.get("buffer", 0)] + v.get("byteOffset", 0)
        v["buffer"] = 0
    for image in images:
        if "uri" not in image:
            continue
        uri = image.pop("uri")
        picture = _resource(uri, read)
        if picture[:4] == b"\x89PNG":
            image["mimeType"] = "image/png"
        elif picture[:4] == b"RIFF" and picture[8:12] == b"WEBP":
            image["mimeType"] = "image/webp"
        else:
            image["mimeType"] = "image/jpeg"
        binary += b"\0" * (-len(binary) % 4)
        image["bufferView"] = len(views)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(picture)})
        binary += picture
    binary += b"\0" * (-len(binary) % 4)  # a GLB's chunks end on four bytes, so the length said is the length there
    doc["buffers"] = [{"byteLength": len(binary)}]
    return join_glb(doc, bytes(binary))


def texture_source(tex: Json) -> int | None:
    """Image index for a glTF texture, preferring `EXT_texture_webp` over core `source`."""
    ext = tex.get("extensions")
    if isinstance(ext, dict):
        webp = cast(Json, ext).get("EXT_texture_webp")
        if isinstance(webp, dict) and "source" in webp:
            return int(cast(Json, webp)["source"])
    src = tex.get("source")
    return int(src) if src is not None else None


def is_plain_doc(doc: Json) -> bool:
    """Whether a glTF doc has no images, skins, morphs, or texture attributes (pure scalar geometry)."""
    if doc.get("images") or doc.get("skins"):
        return False
    return all(
        p.get("mode", TRIANGLES) == TRIANGLES
        and "indices" in p
        and "targets" not in p
        and set(p["attributes"]) <= {"POSITION", "NORMAL", "COLOR_0"}
        for mesh in doc.get("meshes", [])
        for p in mesh["primitives"]
    )


# ---- what is in it -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Surface:
    """One drawn piece in the scene's space: `points` (n, 3), `faces` (m, 3), and how it is coloured."""

    points: Floats
    faces: NDArray[np.int64]
    uv: Floats | None
    colours: Floats | None  # per point, linear RGB
    base: tuple[float, float, float, float]  # the material's colour, linear RGBA
    texture: int | None  # an index into `images`
    double_sided: bool
    wrap: tuple[int, int] = (REPEAT, REPEAT)  # the texture sampler's, across and down
    material: Json = field(default_factory=dict[str, Any])  # as the file has it
    normals: Floats | None = None  # per point as the file has them, in the mesh's own space


@dataclass(frozen=True)
class Held:
    """A surface as its bones hold it: where each point is before they move it, and which four pull it and how hard."""

    points: Floats  # (n, 3), in the space the bones' matrices start from
    bones: NDArray[np.int64]  # (n, 4), indices into `Glb.bones`
    weights: Floats  # (n, 4), each row adding up to 1


class Glb:
    """A self-contained GLB, read. Raises ModelError for one the library cannot show."""

    def __init__(self, data: bytes) -> None:
        self._load(*split_glb(data))

    @classmethod
    def from_parts(cls, doc: Json, binary: bytes) -> "Glb":
        """A GLB already split into JSON and binary chunk, avoiding a `join_glb` round trip."""
        obj = cls.__new__(cls)
        obj._load(doc, binary)
        return obj

    def _load(self, doc: Json, binary: bytes) -> None:
        self.doc, self.binary = doc, binary
        needs = UNREADABLE.intersection(self.doc.get("extensionsRequired", []))
        if needs:
            raise ModelError(f"The model needs {', '.join(sorted(needs))}, which the viewer cannot read.")
        if any("uri" in x for x in [*self.doc.get("buffers", []), *self.doc.get("images", [])]):
            raise ModelError("The model refers to files outside itself; pack it first.")
        try:
            self.surfaces = list(self._scene())
        except (KeyError, IndexError, TypeError, ValueError) as e:
            if isinstance(e, ModelError):
                raise
            raise ModelError("The model's geometry cannot be read.") from e
        if not any(len(s.faces) for s in self.surfaces):
            raise ModelError("The model has no triangles to draw.")
        if not all(np.isfinite(s.points).all() for s in self.surfaces):
            raise ModelError("The model's geometry cannot be read.")

    def view(self, index: int) -> bytes:
        v = self.doc["bufferViews"][index]
        start = v.get("byteOffset", 0)
        return self.binary[start : start + v["byteLength"]]

    def image(self, index: int) -> bytes:
        return self.view(self.doc["images"][index]["bufferView"])

    def numbers(self, index: int) -> Floats:
        """An accessor's rows, as numbers: whole ones that stand for parts of one are made so."""
        a = self.doc["accessors"][index]
        kind = np.dtype(COMPONENTS[a["componentType"]])
        width, count = WIDTHS[a["type"]], a["count"]
        if "sparse" in a or "bufferView" not in a:
            raise ModelError("The model stores its points as sparse data, which the library cannot read.")
        view = self.doc["bufferViews"][a["bufferView"]]
        stride = view.get("byteStride") or kind.itemsize * width
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        rows = np.ndarray((count, width), kind, self.binary, start, (stride, kind.itemsize)).astype(np.float64)
        return rows / np.iinfo(kind).max if a.get("normalized") and kind.kind in "iu" else rows

    @property
    def clips(self) -> list[tuple[str, float]]:
        """Each animation's name and length in seconds, in the file's order."""
        out: list[tuple[str, float]] = []
        try:
            for i, a in enumerate(self.doc.get("animations", [])):
                ends = [float(self.numbers(s["input"])[-1, 0]) for s in a.get("samplers", [])]
                out.append((str(a.get("name") or f"clip{i}"), max(ends, default=0.0)))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ModelError("The model's animation cannot be read.") from e
        return out

    def posed(self, clip: int, seconds: float) -> list[Surface]:
        """The surfaces as animation `clip` has them `seconds` in. The same surfaces in the same order as `surfaces`, so
        a point keeps its index from pose to pose. Morph target weights are not applied."""
        try:
            moved = _moments(self._channels(clip), np.array([seconds]))
            return list(self._scene({i: {path: v[0] for path, v in at.items()} for i, at in moved.items()}))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            if isinstance(e, ModelError):
                raise
            raise ModelError("The model's animation cannot be read.") from e

    def _channels(self, clip: int) -> list[_Channel]:
        animation = self.doc["animations"][clip]
        out: list[_Channel] = []
        for channel in animation["channels"]:
            node, path = channel["target"].get("node"), channel["target"]["path"]
            if node is None or path not in ("translation", "rotation", "scale"):
                continue
            sampler = animation["samplers"][channel["sampler"]]
            times = self.numbers(sampler["input"])[:, 0]
            values = self.numbers(sampler["output"])
            out.append((node, path, times, values, sampler.get("interpolation", "LINEAR")))
        return out

    def held(self) -> list[Held]:
        """How the bones hold each of `surfaces`, in the same order. A part with no skin is held by its own node alone. Of
        more than four bones the four that pull hardest are kept, as live viewers do."""
        try:
            out: list[Held] = []
            first = 0
            for node, count in self._holders():
                for p in self._primitives(node):
                    attributes = p["attributes"]
                    points = self.numbers(attributes["POSITION"])
                    which, weights = np.zeros((len(points), 4), np.int64), np.tile([1.0, 0, 0, 0], (len(points), 1))
                    if "skin" in node:
                        every, pull = self._pulls(attributes)
                        most = np.argsort(-pull, axis=1, kind="stable")[:, :4]
                        which, weights = np.take_along_axis(every, most, 1), np.take_along_axis(pull, most, 1)
                        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
                        if (which >= count).any():
                            raise ModelError("The model's geometry cannot be read.")
                    out.append(Held(points, which + first, weights))
                first += count
            return out
        except (KeyError, IndexError, TypeError, ValueError) as e:
            if isinstance(e, ModelError):
                raise
            raise ModelError("The model's geometry cannot be read.") from e

    def bones(self, clip: int | None = None, times: Sequence[float] = (0.0,)) -> Floats:
        """Every bone's matrix (moments, bones, 4, 4) at `times` seconds into animation `clip`, or as the file stands with
        none. A `Held` point mixed through its bones' matrices is where `posed` has it."""
        try:
            channels = self._channels(clip) if clip is not None else []
            # Every moment at once: a walk through the nodes for each took most of the time a scene takes to prepare.
            world = self._world(self._nodes(_moments(channels, np.array(times, dtype=np.float64))))
            held = [
                self._joints(n["skin"], world) if "skin" in n else world[i][..., None, :, :]
                for i, n in self._drawn(world)
            ]
            return np.concatenate([np.broadcast_to(h, (len(times), *h.shape[-3:])) for h in held], axis=1)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            if isinstance(e, ModelError):
                raise
            raise ModelError("The model's animation cannot be read.") from e

    def _primitives(self, node: Json) -> list[Json]:
        # Lines and points carry no surface.
        return [p for p in self.doc["meshes"][node["mesh"]]["primitives"] if p.get("mode", TRIANGLES) == TRIANGLES]

    def _drawn(self, world: dict[int, Floats]) -> list[tuple[int, Json]]:
        nodes: list[Json] = self.doc.get("nodes", [])
        return [(i, nodes[i]) for i in world if "mesh" in nodes[i]]

    def _holders(self) -> list[tuple[Json, int]]:
        """Each node that draws something, and how many bones hold it, in the order `bones` has them."""
        drawn = self._drawn(self._world(self._nodes()))
        return [(n, len(self.doc["skins"][n["skin"]]["joints"]) if "skin" in n else 1) for _, n in drawn]

    def _nodes(self, moved: dict[int, Json] | None = None) -> list[Json]:
        nodes: list[Json] = self.doc.get("nodes", [])
        return [{**n, **moved[i]} if i in moved else n for i, n in enumerate(nodes)] if moved else nodes

    def _world(self, nodes: list[Json]) -> dict[int, Floats]:
        """Where each node of the scene is, in the order they are drawn: (4, 4), or (moments, 4, 4) for what is moved."""
        scenes: list[Json] = self.doc.get("scenes", [])
        chosen: int = self.doc.get("scene", 0)
        children = {c for n in nodes for c in n.get("children", [])}
        parentless = [i for i in range(len(nodes)) if i not in children]
        roots: list[int] = scenes[chosen].get("nodes", []) if scenes else parentless
        todo: list[tuple[int, Floats]] = [(r, np.eye(4)) for r in roots]
        world: dict[int, Floats] = {}
        while todo:
            index, parent = todo.pop()
            if index in world:  # a node has one parent in glTF; a loop here would never end
                raise ModelError("The model's parts refer to each other in a loop.")
            node = nodes[index]
            world[index] = parent @ _matrix(node)
            todo += [(c, world[index]) for c in node.get("children", [])]
        if not scenes and len(world) < len(nodes):  # a node no parentless one leads to is in a loop
            raise ModelError("The model's parts refer to each other in a loop.")
        return world

    def iter_drawn_primitives(self) -> Iterator[tuple[Floats, NDArray[np.int64], Json]]:
        """Each drawn triangle primitive as `(world_points, faces, primitive_dict)`."""
        world = self._world(self._nodes())
        for index, node in self._drawn(world):
            joints = self._joints(node["skin"], world) if "skin" in node else None
            for p in self._primitives(node):
                attributes = p["attributes"]
                local = self.numbers(attributes["POSITION"])
                if joints is None:
                    place = world[index]
                    points = local @ place[:3, :3].T + place[:3, 3]
                    mirror = bool(np.linalg.det(place[:3, :3]) < 0)
                else:
                    which, weights = self._pulls(attributes)
                    blend = np.einsum("nk,nkij->nij", weights, joints[which])
                    points = np.einsum("nij,nj->ni", blend[:, :3, :3], local) + blend[:, :3, 3]
                    mirror = False
                order = self.numbers(p["indices"])[:, 0] if "indices" in p else np.arange(len(points))
                faces: NDArray[np.int64] = order.astype(np.int64)[: len(order) // 3 * 3].reshape(-1, 3)
                if len(faces) == 0:
                    continue
                if (faces >= len(points)).any():
                    raise ModelError("The model's geometry cannot be read.")
                if mirror:
                    faces = faces[:, ::-1]
                yield points, faces, p

    def _scene(self, moved: dict[int, Json] | None = None) -> Iterator[Surface]:
        world = self._world(self._nodes(moved))
        for index, node in self._drawn(world):
            # A rigged mesh is drawn where its joints put it, and its own node's place is ignored (glTF 2.0, "Skins").
            joints = self._joints(node["skin"], world) if "skin" in node else None
            for p in self._primitives(node):
                yield self._surface(p, world[index]) if joints is None else self._skinned(p, joints)

    def _joints(self, index: int, world: dict[int, Floats]) -> Floats:
        """Each joint's matrix (n, 4, 4), or (moments, n, 4, 4) if any is moved."""
        skin = self.doc["skins"][index]
        joints: list[int] = skin["joints"]
        if "inverseBindMatrices" in skin:
            inverse = self.numbers(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        else:
            inverse = np.broadcast_to(np.eye(4), (len(joints), 4, 4))
        shape = np.broadcast_shapes(*(world[j].shape for j in joints))
        return np.stack([np.broadcast_to(world[j], shape) for j in joints], axis=-3) @ inverse[: len(joints)]

    def _pulls(self, attributes: Json) -> tuple[NDArray[np.int64], Floats]:
        """Which joints pull each point and how hard, all of them."""
        sets = sorted(k.removeprefix("JOINTS_") for k in attributes if k.startswith("JOINTS_"))  # four joints each
        which = np.hstack([self.numbers(attributes[f"JOINTS_{n}"]) for n in sets]).astype(np.int64)
        weights = np.hstack([self.numbers(attributes[f"WEIGHTS_{n}"]) for n in sets])
        return which, weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)

    def _skinned(self, p: Json, joints: Floats) -> Surface:
        attributes = p["attributes"]
        which, weights = self._pulls(attributes)
        blend = np.einsum("nk,nkij->nij", weights, joints[which])
        local = self.numbers(attributes["POSITION"])
        points = np.einsum("nij,nj->ni", blend[:, :3, :3], local) + blend[:, :3, 3]
        flat = self._surface(p, np.eye(4))
        return replace(flat, points=points)

    def _surface(self, p: Json, place: Floats) -> Surface:
        attributes = p["attributes"]
        local = self.numbers(attributes["POSITION"])
        points = local @ place[:3, :3].T + place[:3, 3]
        order = self.numbers(p["indices"])[:, 0] if "indices" in p else np.arange(len(points))
        faces: NDArray[np.int64] = order.astype(np.int64)[: len(order) // 3 * 3].reshape(-1, 3)
        if (faces >= len(points)).any():
            raise ModelError("The model's geometry cannot be read.")
        if np.linalg.det(place[:3, :3]) < 0:  # a mirrored part is wound the other way round
            faces = faces[:, ::-1]
        material: Json = self.doc["materials"][p["material"]] if "material" in p else {}
        pbr = material.get("pbrMetallicRoughness", {})
        slot = pbr.get("baseColorTexture")
        texture = texture_source(self.doc["textures"][slot["index"]]) if slot else None
        laid = slot or material.get("normalTexture")  # a plain colour can still have relief, which needs places too
        coord = f"TEXCOORD_{laid.get('texCoord', 0)}" if laid else ""
        chosen = self.doc["textures"][slot["index"]].get("sampler") if slot else None
        sampler: Json = self.doc["samplers"][chosen] if chosen is not None else {}
        for name in (coord, "COLOR_0"):
            if name in attributes and len(self.numbers(attributes[name])) != len(points):
                raise ModelError("The model's geometry cannot be read.")
        r, g, b, a = pbr.get("baseColorFactor", [1, 1, 1, 1])
        return Surface(
            normals=self.numbers(attributes["NORMAL"]) if "NORMAL" in attributes else None,
            points=points,
            faces=faces,
            uv=self.numbers(attributes[coord]) if coord in attributes else None,
            colours=self.numbers(attributes["COLOR_0"])[:, :3] if "COLOR_0" in attributes else None,
            base=(r, g, b, a),
            texture=texture,
            double_sided=bool(material.get("doubleSided")),
            wrap=(sampler.get("wrapS", REPEAT), sampler.get("wrapT", REPEAT)),
            material=material,
        )

    @property
    def triangles(self) -> int:
        return sum(len(s.faces) for s in self.surfaces)

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The lowest and highest corner of what is drawn."""
        low = np.min([s.points[s.faces].reshape(-1, 3).min(axis=0) for s in self.surfaces if len(s.faces)], axis=0)
        high = np.max([s.points[s.faces].reshape(-1, 3).max(axis=0) for s in self.surfaces if len(s.faces)], axis=0)
        a, b, c = (float(v) for v in low)
        x, y, z = (float(v) for v in high)
        return (a, b, c), (x, y, z)

    @property
    def size(self) -> tuple[float, float, float]:
        """Width, height and depth in the file's units, which glTF says are metres."""
        (a, b, c), (x, y, z) = self.bounds
        return x - a, y - b, z - c

    @property
    def animations(self) -> int:
        return len(self.doc.get("animations", []))


def _moments(channels: list[_Channel], when: Floats) -> dict[int, Json]:
    """What each node an animation moves is at each time: its values (moments, n)."""
    moved: dict[int, Json] = {}
    for node, path, times, values, how in channels:
        moved.setdefault(node, {})[path] = _sample(times, values, when, how, path == "rotation")
    return moved


def _sample(times: Floats, values: Floats, when: Floats, how: str, turn: bool) -> Floats:
    """One channel's value at each time (moments, n), held at its ends. A cubic spline's keys are (in tangent, value, out
    tangent)."""
    cubic = how == "CUBICSPLINE"
    keys = values[1::3] if cubic else values
    after = np.searchsorted(times, when, side="right")
    out = keys[np.clip(after - 1, 0, len(times) - 1)].astype(np.float64)
    between = (after > 0) & (after < len(times))
    if how == "STEP" or not between.any():
        return out
    after = after[between]
    before = after - 1
    a, b = keys[before], keys[after]
    span = (times[after] - times[before])[:, None]
    t = (when[between] - times[before])[:, None] / span
    if cubic:
        leaving, arriving = values[3 * before + 2] * span, values[3 * after] * span
        t2, t3 = t * t, t * t * t
        out[between] = (
            (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * leaving + (3 * t2 - 2 * t3) * b + (t3 - t2) * arriving
        )
    else:
        out[between] = slerp(a, b, t) if turn else a + (b - a) * t
    return out


def slerp(a: Floats, b: Floats, t: Floats) -> Floats:
    """Part of the way from each rotation to another at an even speed, the short way round."""
    dot = (a * b).sum(axis=1, keepdims=True)
    b, dot = np.where(dot < 0, -b, b), np.abs(dot)  # below nought it is the same turn written the other way round
    near = dot > 0.9995  # nearly the same: a straight line, made unit length by `_matrix`, and no division by zero
    angle = np.arccos(np.where(near, 0.0, dot))
    even = (a * np.sin((1 - t) * angle) + b * np.sin(t * angle)) / np.sin(angle)
    return np.where(near, a + (b - a) * t, even)


def _matrix(node: Json) -> Floats:
    """A node's own place (4, 4), or (moments, 4, 4) where an animation gave it a value for each."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF writes columns first
    turn, scale, place = (
        np.asarray(node.get(path, still), dtype=np.float64)
        for path, still in (("rotation", [0, 0, 0, 1]), ("scale", [1, 1, 1]), ("translation", [0, 0, 0]))
    )
    long = np.sqrt((turn * turn).sum(axis=-1, keepdims=True))
    x, y, z, w = np.moveaxis(turn / np.where(long == 0, 1.0, long), -1, 0)
    out = np.zeros((*np.broadcast_shapes(turn.shape[:-1], scale.shape[:-1], place.shape[:-1]), 4, 4))
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    out[..., :3, :3] *= scale[..., None, :]
    out[..., :3, 3] = place
    out[..., 3, 3] = 1
    return out
