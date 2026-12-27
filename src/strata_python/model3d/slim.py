"""A GLB without what nobody can see: the same picture, parts, materials and moves in a smaller file.

What makes a model file large is rarely its shape. An exporter keys every bone in every move, still or not, writes how hard
a bone pulls to seven figures, and says one set of times once per bone. `slim` is the last step of anything that makes a
model, and does no harm to one from elsewhere: the numbers of the file stay in core glTF, so every reader reads it.
It never drops a point or a triangle; `detail` and `looks.light` do that."""

import copy
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d.gltf import COMPONENTS, WIDTHS, Floats, Glb, Json, join_glb, slerp

FLOAT, BYTE, SHORT = 5126, 5121, 5123
VERTICES, INDICES = 34962, 34963
REST: dict[str, list[float]] = {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}
TURN = 0.0015  # radians a bone may be out, about a twelfth of a degree
SHIFT = 1 / 500  # of how far the move takes it
FINE = 15  # bits a place is kept to, of the whole model's size: a thirtieth of a point of a picture 1,000 across


def slim(data: bytes) -> bytes:
    """`data` with nothing in it that does not show: `ModelError` if it is no GLB the library can read. A file that refers
    to its numbers in a way not known here (an extension's own arrays) is given back as it is."""
    model = Glb(data)
    doc = copy.deepcopy(model.doc)
    if not _known(doc):
        return data
    out = _Out(doc, model)
    # One grid for the whole file, in the measure its numbers are in: two pieces that meet must go on meeting.
    points = [model.numbers(p["attributes"]["POSITION"]) for m in doc.get("meshes", []) for p in m["primitives"]]
    size = max((float(np.ptp(at, axis=0).max()) for at in points if len(at)), default=1.0)
    grid = FINE - int(np.ceil(np.log2(max(size, 1e-9))))
    for mesh in doc.get("meshes", []):
        for p in mesh["primitives"]:
            held: Json = p["attributes"]
            for name, i in held.items():
                held[name] = out.vertices(name, i, grid, alone="WEIGHTS_1" not in held)
            if "indices" in p:
                p["indices"] = out.indices(p["indices"])
            for target in p.get("targets", []):
                for name, i in target.items():
                    target[name] = out.same(i, VERTICES)
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = out.same(skin["inverseBindMatrices"])
    for animation in doc.get("animations", []):
        _quieter(animation, doc.get("nodes", []), model, out)
    for image in doc.get("images", []):
        image["bufferView"] = out.block(model.view(image["bufferView"]))
    out.finish()
    small = join_glb(doc, bytes(out.binary))
    return small if len(small) < len(data) else data


def _known(doc: Json) -> bool:
    """Whether every place the file's arrays are named from is one that `slim` changes too."""
    if any("sparse" in a or "bufferView" not in a for a in doc.get("accessors", [])):
        return False
    rest = {
        k: v
        for k, v in doc.items()
        if k not in ("accessors", "bufferViews", "buffers", "images", "meshes", "animations", "skins")
    }
    # An extension may stand anywhere: what one says inside a mesh or a move counts as much as what stands beside them.
    inside = [
        *(p.get("extensions") for m in doc.get("meshes", []) for p in [m, *m["primitives"]]),
        *(x.get("extensions") for a in doc.get("animations", []) for x in [a, *a.get("samplers", [])]),
        *(
            x.get("extensions")
            for k in ("accessors", "bufferViews", "buffers", "images", "skins")
            for x in doc.get(k, [])
        ),
    ]
    return not _names_arrays([rest, inside])


def _names_arrays(x: object) -> bool:
    if isinstance(x, dict):
        named = cast(Json, x)
        return any(
            k in ("bufferView", "bufferViews", "accessor", "accessors", "attributes", "buffer") or _names_arrays(v)
            for k, v in named.items()
        )
    return isinstance(x, list) and any(_names_arrays(v) for v in cast(list[object], x))


class _Out:
    """The new file's arrays: each written once, however often it is named."""

    def __init__(self, doc: Json, model: Glb) -> None:
        self.doc, self.model = doc, model
        self.binary = bytearray()
        self.views: list[Json] = []
        self.accessors: list[Json] = []
        self.written: dict[Any, int] = {}
        self.moves = bytearray()  # every key of every move, in one view

    def block(self, data: bytes, target: int | None = None) -> int:
        self.binary += b"\0" * (-len(self.binary) % 4)
        view: Json = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.binary += data
        self.views.append(view)
        return len(self.views) - 1

    def add(self, rows: NDArray[Any], like: Json, target: int | None = None, *, key: bool = False) -> int:
        """The accessor of `rows`, of the type `like` has. `key` puts it among the moves' own numbers."""
        data = rows.tobytes()
        codes = {np.dtype(kind): code for code, kind in COMPONENTS.items()}
        a: Json = {"componentType": codes[rows.dtype], "count": len(rows), "type": like["type"]}
        if like.get("normalized"):
            a["normalized"] = True
        if "min" in like and "max" in like:
            a.update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())
        name = (data, target, key, *sorted((k, str(v)) for k, v in a.items()))
        if name not in self.written:
            if key:
                self.moves += b"\0" * (-len(self.moves) % 4)
                a["byteOffset"] = len(self.moves)
                a["bufferView"] = -1
                self.moves += data
            else:
                a["bufferView"] = self.block(data, target)
            self.accessors.append(a)
            self.written[name] = len(self.accessors) - 1
        return self.written[name]

    def raw(self, index: int) -> tuple[NDArray[Any], Json]:
        """An accessor's numbers as the file keeps them."""
        a = self.model.doc["accessors"][index]
        kind = np.dtype(COMPONENTS[a["componentType"]])
        view = self.model.doc["bufferViews"][a["bufferView"]]
        width = WIDTHS[a["type"]]
        stride = view.get("byteStride") or kind.itemsize * width
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        rows = np.ndarray((a["count"], width), kind, self.model.binary, start, (stride, kind.itemsize))
        return rows.copy(), a

    def same(self, index: int, target: int | None = None) -> int:
        rows, a = self.raw(index)
        return self.add(rows, a, target)

    def indices(self, index: int) -> int:
        rows, a = self.raw(index)
        if rows.max(initial=0) < 65535:
            rows = rows.astype("<u2")
        return self.add(rows, a, INDICES)

    def vertices(self, name: str, index: int, grid: int, *, alone: bool) -> int:
        rows, a = self.raw(index)
        floats = a["componentType"] == FLOAT
        if name == "POSITION" and floats:
            rows = short(rows, grid)
        elif name in ("NORMAL", "TANGENT") and floats:
            rows = short(rows, 10)
        elif name.startswith("TEXCOORD") and floats:
            rows = short(rows, 14)
        elif name.startswith("JOINTS") and rows.max(initial=0) < 256:
            rows = rows.astype("u1")
        elif name == "WEIGHTS_0" and floats and alone:
            return self.add(_pulls(rows), {**a, "normalized": True}, VERTICES)
        return self.add(rows, a, VERTICES if rows.itemsize * rows.shape[1] % 4 == 0 else None)

    def finish(self) -> None:
        if self.moves:
            at = self.block(bytes(self.moves))
            for a in self.accessors:
                if a["bufferView"] == -1:
                    a["bufferView"] = at
        self.doc["accessors"], self.doc["bufferViews"] = self.accessors, self.views
        self.doc["buffers"] = [{"byteLength": len(self.binary) + -len(self.binary) % 4}]


def short(rows: NDArray[Any], bits: int | NDArray[np.int64]) -> NDArray[np.float32]:
    """To the nearest 1/2**bits: the rest of each number is then noughts, which zip to nothing."""
    fine = 2.0 ** np.asarray(bits, dtype=np.float64)
    return (np.round(rows.astype(np.float64) * fine) / fine + 0.0).astype("<f4")


def _pulls(rows: NDArray[Any]) -> NDArray[Any]:
    """How hard each bone pulls, in 255ths that add up to 255."""
    whole = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-12) * 255
    out = np.floor(whole)
    # What rounding down left over goes to those it took the most from, one each.
    order = np.argsort(np.argsort(out - whole, axis=1, kind="stable"), axis=1, kind="stable")
    return (out + (order < 255 - out.sum(axis=1, keepdims=True))).astype("u1")


def _quieter(animation: Json, nodes: list[Json], model: Glb, out: _Out) -> None:
    """The move without the keys that change nothing: a bone's that stays at rest, and those the ones beside them imply."""
    samplers: list[Json] = []
    channels: list[Json] = []
    ends = [float(model.numbers(s["input"])[-1, 0]) for s in animation["samplers"]]
    spare: tuple[Json, Json] | None = None
    longest = 0.0
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        path, node = channel["target"].get("path"), channel["target"].get("node")
        how = sampler.get("interpolation", "LINEAR")
        times, values = out.raw(sampler["input"])[0], out.raw(sampler["output"])[0]
        made = {k: v for k, v in sampler.items() if k not in ("input", "output")}
        like = model.doc["accessors"][sampler["output"]]
        end = float(times[-1, 0])
        if path in ("translation", "rotation", "scale") and like["componentType"] == FLOAT and how != "CUBICSPLINE":
            if _still(values, path):
                rest = cast(list[float], {**REST, **(nodes[node] if node is not None else {})}[path])
                keep = [0, -1] if len(times) > 1 else [0]
                times, values = times[keep], values[keep]
                at_rest = (
                    node is not None
                    and "matrix" not in nodes[node]
                    and _still(np.vstack([values, np.array([rest])]), path)
                )
                made.pop("interpolation", None)
                made.update(input=(times, sampler), output=(values, like))
                if at_rest:
                    if spare is None or end > spare[1]["end"]:
                        spare = (channel, {**made, "end": end})
                    continue
            elif how == "LINEAR":
                keep = _keys(times[:, 0], values.astype(np.float64), path)
                times, values = times[keep], values[keep]
            values = short(values, 14 - max(0, int(np.ceil(np.log2(max(float(np.abs(values).max()), 1e-9))))))
        longest = max(longest, end)
        made.update(input=(times, sampler), output=(values, like))
        samplers.append(made)
        channels.append({**channel, "sampler": len(samplers) - 1})
    # A move lasts as long as its longest channel, so when that one is at rest it stays, to hold the end.
    if spare is not None and (max(ends) > longest or not channels):
        made = {k: v for k, v in spare[1].items() if k != "end"}
        samplers.append(made)
        channels.append({**spare[0], "sampler": len(samplers) - 1})
    for s in samplers:
        (times, was), (values, like) = s["input"], s["output"]
        s["input"] = out.add(times, model.doc["accessors"][was["input"]], key=True)
        s["output"] = out.add(values, like, key=True)
    animation["samplers"], animation["channels"] = samplers, channels


def _still(values: NDArray[Any], path: str) -> bool:
    if path == "rotation":
        return bool((np.abs(values.astype(np.float64) @ values[0]) > 1 - 1e-7).all())
    return bool((np.abs(values - values[0]).max(axis=0) <= 1e-5 * max(float(np.abs(values).max()), 1e-9)).all())


def _keys(times: Floats, values: Floats, path: str) -> list[int]:
    """Which keys to keep so that going evenly from one to the next is never far from any of those left out."""
    turning = path == "rotation"
    most = TURN if turning else SHIFT * max(float(np.ptp(values, axis=0).max()), 1e-12)
    keep, at = [0], 0
    while at < len(times) - 1:
        # The furthest key that will do: doubling, then halving between what did and what did not.
        good, step = at + 1, 2
        while at + step < len(times) and _off(times, values, at, at + step, turning) <= most:
            good, step = at + step, step * 2
        bad = min(at + step, len(times))
        while bad - good > 1:
            half = (good + bad) // 2
            good, bad = (half, bad) if _off(times, values, at, half, turning) <= most else (good, half)
        at = good
        keep.append(at)
    return keep


def _off(times: Floats, values: Floats, a: int, b: int, turning: bool) -> float:
    """The furthest any key between `a` and `b` is from the way straight from one to the other."""
    share = ((times[a + 1 : b] - times[a]) / max(times[b] - times[a], 1e-12))[:, None]
    if not turning:
        return float(np.abs(values[a] + (values[b] - values[a]) * share - values[a + 1 : b]).max(initial=0))
    way = slerp(values[a][None], values[b][None], share)
    near = np.clip(np.abs((way * values[a + 1 : b]).sum(axis=1)), 0, 1)
    return float((2 * np.arccos(near)).max(initial=0))
