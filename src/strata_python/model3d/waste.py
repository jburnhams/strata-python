"""Triangles a model pays for and nobody gets anything from, and places it has too few: what a generator's test
holds to a budget.

`audit` measures four kinds, each with its usual cause:

- `empty`: no area (a lathe or sphere closing on its own axis with quads).
- `doubled`: the same three corners, facing the same way, twice.
- `hidden`: never seen from any of 42 directions round the model (one solid pushed into another).
- `spare`: could go without any surface moving more than `SAME` of the model's size (flat faces cut into many,
  curves cut finer than shows). Measured on closed shapes only, which is what the simplifier can judge: the triangles
  of any other shape are counted as `unjudged`, not as clean.

And the reverse, `coarse`: a triangle on a curve cut so roughly that its straight edge shows. Two faces turning by less
than `SHARP`, and lit as one surface (the file gives their shared corners the same normals), are a curve; it shows when
it would stand off the edge by more than `SHOWS` of the model's size.

The pose is the file's own, so what a clip would open up counts as hidden; see-through shapes hide nothing."""

# numpy and manifold3d type several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d import detail, gltf

SAME = 0.001  # of the longest side: a surface moved less than this looks the same
SHARP = 50.0  # degrees
SHOWS = 0.002  # of the longest side: two points of a picture 1,000 across
GRID = 256  # cells across the model in each view
SAMPLES = 1_000_000  # points spread over the surface by area, on top of seven fixed ones a triangle

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Waste:
    """What one shape, or a whole model, wastes, in triangles. A triangle may be counted under more than one kind."""

    name: str
    triangles: int
    empty: int = 0
    doubled: int = 0
    hidden: int = 0
    spare: int = 0
    unjudged: int = 0
    coarse: int = 0

    @property
    def share(self) -> float:
        """The largest single kind, as a share of the triangles: what a budget is set against."""
        return max(self.empty, self.doubled, self.hidden, self.spare) / self.triangles if self.triangles else 0.0

    def __str__(self) -> str:
        found = ", ".join(
            f"{n} {k}" for k in ("empty", "doubled", "hidden", "spare", "unjudged", "coarse") if (n := getattr(self, k))
        )
        return f"{self.name}: {self.triangles} triangles" + (f" ({found})" if found else "")


def total(parts: list[Waste], name: str = "total") -> Waste:
    return Waste(
        name,
        *(
            sum(getattr(p, k) for p in parts)
            for k in ("triangles", "empty", "doubled", "hidden", "spare", "unjudged", "coarse")
        ),
    )


def _directions() -> Floats:
    """42 ways to look, spread evenly: the corners and edge middles of an icosahedron."""
    t = (1 + 5**0.5) / 2
    base = [(a, b * t, 0.0) for a in (-1, 1) for b in (-1, 1)]
    corners = np.array([np.roll(v, k) for v in base for k in range(3)])
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)
    apart = np.linalg.norm(corners[:, None] - corners[None], axis=2)
    near = apart[apart > 0].min() * 1.01
    middles = [corners[i] + corners[j] for i in range(12) for j in range(i + 1, 12) if apart[i, j] < near]
    out = np.concatenate([corners, np.array(middles)])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _closed_up(depth: Floats) -> Floats:
    """A cell no point happened to land in takes its neighbours' depth, without outlines growing: each cell the
    nearest of the nine round it, then each the farthest of those."""
    for best in (np.minimum, np.maximum):
        for axis in (0, 1):
            depth = best(depth, best(np.roll(depth, 1, axis), np.roll(depth, -1, axis)))
    return depth


def _seen(corners: Floats, solid: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Which triangles (n, 3, 3) show from somewhere. Points over each are dropped onto a grid from every direction,
    and one as near as anything in its cell is seen. Coarse on purpose: when unsure it says seen."""
    n = len(corners)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    many = rng.multinomial(SAMPLES, area / area.sum()) if area.sum() else np.zeros(n, int)
    fixed = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [20, 1, 1], [1, 20, 1], [1, 1, 20]], dtype=np.float64)
    fixed /= fixed.sum(axis=1, keepdims=True)
    of = np.concatenate([np.repeat(np.arange(n), len(fixed)), np.repeat(np.arange(n), many)])
    u = rng.random((int(many.sum()), 2))
    u[u.sum(axis=1) > 1] = 1 - u[u.sum(axis=1) > 1]
    weights = np.concatenate([np.tile(fixed, (n, 1)), np.column_stack([1 - u.sum(axis=1), u])])
    points = np.einsum("ij,ijk->ik", weights, corners[of])
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    low = points.min(axis=0)
    size = max(float(np.ptp(points, axis=0).max()), 1e-9)
    points -= low + np.ptp(points, axis=0) / 2
    cell = size / GRID
    seen = np.zeros(n, bool)
    wide = int(GRID * 1.8) + 2
    blocking = solid[of]
    for ahead in _directions():
        right = np.cross(ahead, (0.0, 0.0, 1.0) if abs(ahead[2]) < 0.9 else (1.0, 0.0, 0.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, ahead)
        x = np.floor(points @ right / cell).astype(np.int64) + wide // 2
        y = np.floor(points @ up / cell).astype(np.int64) + wide // 2
        at = y * wide + x
        depth = points @ ahead  # smaller is nearer to someone looking along `ahead`
        nearest = np.full(wide * wide, np.inf)
        np.minimum.at(nearest, at[blocking], depth[blocking])
        nearest = _closed_up(nearest.reshape(wide, wide)).reshape(-1)
        # A surface seen on the slant covers a range of depths within one cell.
        facing = np.abs(normal @ ahead)
        slack = cell * np.minimum(np.sqrt(1 - facing**2) / np.maximum(facing, 0.2), 4.0) + cell * 0.5
        seen[of[depth <= nearest[at] + slack[of]]] = True
    return seen


def _spare(points: NDArray[np.float32], faces: NDArray[np.uint32], share: float) -> int:
    """How many fewer triangles the same shape needs, its surface staying within `share`."""
    found = detail._simplify(points, faces, [(share, 1.0)])
    return len(faces) - len(found[0][1]) if found else 0


def _closed(keys: NDArray[np.int64]) -> bool:
    """Whether every edge of these faces (corners by place) is met by one going the other way."""
    edges = np.concatenate([keys[:, [0, 1]], keys[:, [1, 2]], keys[:, [2, 0]]])
    there, counts = np.unique(edges, axis=0, return_counts=True)
    back, others = np.unique(edges[:, ::-1], axis=0, return_counts=True)
    return bool(len(edges)) and np.array_equal(there, back) and np.array_equal(counts, others)


def _coarse(keys: NDArray[np.int64], three: Floats, normals: Floats, size: float) -> int:
    """How many faces are flat pieces of a curve, wide enough for the flatness to show."""
    cross = np.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0])
    normal = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-20)
    edges = np.sort(np.concatenate([keys[:, [0, 1]], keys[:, [1, 2]], keys[:, [2, 0]]]), axis=1)
    long = np.linalg.norm(np.concatenate([three[:, i] - three[:, (i + 1) % 3] for i in range(3)]), axis=1)
    face = np.tile(np.arange(len(keys)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    pair = np.flatnonzero((edges[order[1:]] == edges[order[:-1]]).all(axis=1))
    a, b = order[pair], order[pair + 1]
    wide = np.linalg.norm(cross, axis=1)[face] / np.maximum(long, 1e-20)  # across the edge: where the curve bends
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", normal[face[a]], normal[face[b]]), -1, 1))
    # Smooth: each corner the two share is lit the same way from both, so the file means it to look round.
    lit = normals.reshape(-1, 3)
    same = np.ones(len(a), bool)
    for end in range(2):
        corner = edges[a, end]
        ours = lit[face[a] * 3 + (keys[face[a]] == corner[:, None]).argmax(axis=1)]
        theirs = lit[face[b] * 3 + (keys[face[b]] == corner[:, None]).argmax(axis=1)]
        same &= np.einsum("ij,ij->i", ours, theirs) > 0.999
    shows = (
        same
        & (turn > np.radians(1))
        & (turn < np.radians(SHARP))
        & (np.minimum(wide[a], wide[b]) * np.tan(turn / 4) / 2 > size * SHOWS)
    )
    return len(np.unique(np.concatenate([face[a][shows], face[b][shows]])))


def audit(data: bytes) -> list[Waste]:
    """One `Waste` for each shape of a GLB as it is drawn (a mesh used twice counts twice). `total` adds them."""
    model = gltf.Glb(data)
    shapes: list[tuple[str, NDArray[np.float32], NDArray[np.uint32], bool]] = []
    lit: list[Floats] = []
    for i, s in enumerate(model.surfaces):
        points = s.points.astype(np.float32)
        if s.colours is not None:
            points = np.concatenate([points, s.colours.astype(np.float32)], axis=1)
        lit.append(np.zeros((len(s.points), 3)) if s.normals is None else s.normals)
        solid = s.material.get("alphaMode", "OPAQUE") != "BLEND"
        shapes.append(
            (f"{i} {s.material.get('name', '')}".strip(), points, s.faces.reshape(-1, 3).astype(np.uint32), solid)
        )
    corners = np.concatenate([p[f][:, :, :3] for _, p, f, _ in shapes]).astype(np.float64)
    solid = np.concatenate([np.full(len(f), s) for _, _, f, s in shapes])
    size = float(np.ptp(corners.reshape(-1, 3), axis=0).max())
    seen = _seen(corners, solid)
    out: list[Waste] = []
    start = 0
    for (name, points, faces, _), normals in zip(shapes, lit, strict=True):
        three = points[faces][:, :, :3].astype(np.float64)
        cross = np.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0])
        empty = np.linalg.norm(cross, axis=1) <= (size * 1e-5) ** 2
        _, where = np.unique(np.round(points[:, :3] / (size * 1e-6 or 1)), axis=0, return_inverse=True)
        keys = where.reshape(-1)[faces]
        solid_faces, solid_three = keys[~empty], three[~empty]
        turn = (np.arange(3) + keys.argmin(axis=1)[:, None]) % 3
        keys = np.take_along_axis(keys, turn, axis=1)[~empty]
        here = seen[start : start + len(faces)]
        start += len(faces)
        out.append(
            Waste(
                name,
                len(faces),
                int(empty.sum()),
                len(keys) - len(np.unique(keys, axis=0)),
                int((~here & ~empty).sum()),
                _spare(points, faces, size * SAME),
                0 if _closed(solid_faces) else len(faces),
                _coarse(solid_faces, solid_three, normals[faces][~empty], size),
            )
        )
    return out
