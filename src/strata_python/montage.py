"""Choose the best N pictures of one person over a date range, for a montage of aligned faces.

An app (strata-models' `montage-set`, strata-reels) has a person's faces, each with its box, landmarks, pose, size, date and optionally an
age estimate and the brightness of its crop. A montage cuts every one to the same frame with the eyes on the same two points, so what
makes a set good is partly each picture (a large, frontal face, with picture around it that survives the cut) and partly the set (ages
spread evenly over the range, pose and light alike from one to the next, no two from the same day). This module scores both and searches
for the subset of N that scores best, by `strata_python.search.anneal_subset` (simulated annealing with a swap move); the score is exact, so no noise handling is needed.

    faces = [Face(key=..., taken_at=..., box=..., kps=..., width=..., height=..., yaw=..., pitch=..., age=..., est_age=...), ...]
    kept, dropped = date_outliers(faces)                 # a picture whose date disagrees with what its face looks like
    got = pick(kept, 24, start=t0, end=t1, seed=1)       # got.faces in time order, got.score, got.parts
    align = alignment(got.faces[0], Target())            # where to put it: scale, turn, offset, and how much of the frame it fills

Everything is stdlib and deterministic for a seed. Nothing reads a picture: brightness and the like are the caller's measurements."""

from __future__ import annotations

import dataclasses
import math
import random
import statistics
from collections.abc import Sequence

from strata_python.search import anneal_subset

Point = tuple[float, float]
SECONDS_PER_DAY = 86400.0
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY


@dataclasses.dataclass(frozen=True)
class Face:
    """One candidate: a person's face in one picture. Pixels are the upright picture's. `yaw` and `pitch` are degrees from facing the camera
    (the roll is not here: the eye line turns it out). `taken_at` is None for a picture with no date; `age` is the person's age at `taken_at` from their birth date, `est_age` what an age
    model sees in the face, `quality` an optional 0..1 reading of how clean the face is (a recogniser's feature norm, scaled), `luma` the
    mean brightness of the face crop (0..1) and `warmth` its red-against-blue balance, both optional."""

    key: str
    taken_at: float | None
    box: tuple[float, float, float, float]
    kps: tuple[Point, Point, Point, Point, Point]
    width: float
    height: float
    yaw: float = 0.0
    pitch: float = 0.0
    quality: float | None = None
    luma: float | None = None
    warmth: float | None = None
    age: float | None = None
    est_age: float | None = None

    @property
    def iod(self) -> float:
        """Distance between the eyes in the picture's pixels."""
        return math.dist(self.kps[0], self.kps[1])


@dataclasses.dataclass(frozen=True)
class Target:
    """The frame every face is cut to: its size, where the middle of the eyes sits (as a fraction of the frame) and how far apart the eyes
    are (as a fraction of its width). Roomy by default (eyes 28 % of the width), so a face keeps picture around it."""

    width: int = 512
    height: int = 512
    eye_x: float = 0.5
    eye_y: float = 0.40
    iod: float = 0.28


@dataclasses.dataclass(frozen=True)
class Alignment:
    """Source pixel `p` goes to `scale * R(rotation_deg) * (p - eyes) + target eyes`. `coverage` is the share of the frame the picture
    fills (1 when nothing is padding), `native` how far the face fills its place without being enlarged (1 when the original has at least
    the pixels the frame wants, less when it is blown up)."""

    scale: float
    rotation_deg: float
    tx: float
    ty: float
    coverage: float
    native: float


def eyes(f: Face) -> Point:
    """The middle of the eyes."""
    return ((f.kps[0][0] + f.kps[1][0]) / 2.0, (f.kps[0][1] + f.kps[1][1]) / 2.0)


def alignment(f: Face, t: Target = Target(), grid: int = 16) -> Alignment:
    """How `f` is placed in the frame `t`: the eye line made level, the eyes' distance made `t.iod` of the width, the middle of the eyes put
    at `(t.eye_x, t.eye_y)`; and how much of the frame that leaves covered by the picture, counted on a `grid` x `grid` set of points."""
    dx, dy = f.kps[1][0] - f.kps[0][0], f.kps[1][1] - f.kps[0][1]
    iod = math.hypot(dx, dy)
    if iod <= 0.0:
        return Alignment(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    want = t.iod * t.width
    scale = want / iod
    angle = -math.degrees(math.atan2(dy, dx))  # turning by this makes the eye line level
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    ex, ey = eyes(f)
    gx, gy = t.eye_x * t.width, t.eye_y * t.height
    inside = 0
    for i in range(grid):
        for j in range(grid):
            ox, oy = (i + 0.5) / grid * t.width, (j + 0.5) / grid * t.height
            ux, uy = (ox - gx) / scale, (oy - gy) / scale  # back into the source, turned the other way
            sx, sy = ex + c * ux + s * uy, ey - s * ux + c * uy
            inside += 0.0 <= sx <= f.width and 0.0 <= sy <= f.height
    return Alignment(
        scale,
        angle,
        gx - scale * (c * ex - s * ey),
        gy - scale * (s * ex + c * ey),
        inside / grid**2,
        min(1.0, iod / want),
    )


@dataclasses.dataclass(frozen=True)
class Weights:
    """How the parts add up (they are normalised): the faces themselves and the set as a whole."""

    resolution: float = 0.35
    coverage: float = 0.25
    frontal: float = 0.25
    quality: float = 0.15
    face: float = 0.45  # a set's mean face score
    ages: float = 0.30  # evenness over the range
    alike: float = 0.25  # pose, light, size and warmth from one to the next


def face_score(f: Face, t: Target = Target(), w: Weights = Weights()) -> float:
    """0..1 for one picture alone: pixels the face has, picture left around it after the cut, how frontal, how clean."""
    a = alignment(f, t)
    front = max(0.0, 1.0 - math.hypot(f.yaw, f.pitch) / 45.0)
    parts = [(w.resolution, a.native), (w.coverage, a.coverage), (w.frontal, front)]
    if f.quality is not None:
        parts.append((w.quality, min(1.0, max(0.0, f.quality))))
    total = sum(p for p, _ in parts)
    return sum(p * v for p, v in parts) / total if total > 0 else 0.0


def _spread(values: Sequence[float], unit: float) -> float:
    """1 when all are equal, falling to 0 as their standard deviation reaches `unit`."""
    return 1.0 - min(1.0, statistics.pstdev(values) / unit) if len(values) > 1 else 1.0


def evenness(positions: Sequence[float], lo: float, hi: float) -> float:
    """1 when `positions` (sorted) sit at the middles of `len` equal slices of `lo..hi`, falling as they drift or bunch."""
    n = len(positions)
    if n == 0 or hi <= lo:
        return 1.0 if n else 0.0
    step = (hi - lo) / n
    dev = [abs(p - (lo + (i + 0.5) * step)) for i, p in enumerate(sorted(positions))]
    return max(0.0, 1.0 - statistics.fmean(dev) / step)


def position(f: Face, by_age: bool = False) -> float:
    """Where a face sits on the range, in years: the person's age when `by_age` (every face of the pool has one), else the date. One
    unit for the whole pool, so removing a single age reading cannot change what the others mean."""
    when = f.taken_at if f.taken_at is not None else 0.0
    return f.age if by_age and f.age is not None else when / SECONDS_PER_YEAR


def set_parts(
    faces: Sequence[Face], lo: float, hi: float, t: Target = Target(), w: Weights = Weights(), by_age: bool = False
) -> dict[str, float]:
    """The set's parts, each 0..1: `face` (mean of the pictures' scores), `ages` (evenness of `position` over `lo..hi`, in the same unit: ages when `by_age`, else years),
    `alike` (pose, light, size and warmth varying little, and no two pictures from one day: a day twice costs its share)."""
    if not faces:
        return {"face": 0.0, "ages": 0.0, "alike": 0.0}
    mean_face = statistics.fmean(face_score(f, t, w) for f in faces)
    ages = evenness([position(f, by_age) for f in faces], lo, hi)
    alike = [_spread([f.yaw for f in faces], 20.0), _spread([f.pitch for f in faces], 20.0)]
    alike.append(_spread([math.log(max(alignment(f, t, 4).scale, 1e-6)) for f in faces], 0.7))
    luma = [f.luma for f in faces if f.luma is not None]
    if len(luma) > 1:
        alike.append(_spread(luma, 0.15))
    warm = [f.warmth for f in faces if f.warmth is not None]
    if len(warm) > 1:
        alike.append(_spread(warm, 0.15))
    days = [int((f.taken_at or 0.0) // SECONDS_PER_DAY) for f in faces]
    alike.append(1.0 - (len(days) - len(set(days))) / len(days))
    return {"face": mean_face, "ages": ages, "alike": statistics.fmean(alike)}


def set_score(
    faces: Sequence[Face], lo: float, hi: float, t: Target = Target(), w: Weights = Weights(), by_age: bool = False
) -> float:
    """The set's score, 0..1: its parts weighted by `w.face`, `w.ages` and `w.alike`."""
    p = set_parts(faces, lo, hi, t, w, by_age)
    total = w.face + w.ages + w.alike
    return (w.face * p["face"] + w.ages * p["ages"] + w.alike * p["alike"]) / total if total > 0 else 0.0


def _dated(f: Face) -> bool:
    return f.taken_at is not None and math.isfinite(f.taken_at)


def date_outliers(faces: Sequence[Face], tolerance_years: float = 3.0) -> tuple[list[Face], dict[str, str]]:
    """Split off pictures whose date cannot be right: no date at all (`taken_at` None or not a number; a date before 1970 is a date), or an
    age model that sees a face much older or younger than the date says, beyond what the model's own bias and noise explain (the median gap,
    taken over the dated pictures only, is removed; the cut is `tolerance_years` or three robust standard deviations of the gaps, whichever
    is wider; under five readings nothing is dropped for age). Answers `(kept, {key: reason})`."""
    gaps = {f.key: f.est_age - f.age for f in faces if _dated(f) and f.est_age is not None and f.age is not None}
    judge = len(gaps) >= 5
    centre = statistics.median(gaps.values()) if judge else 0.0
    mad = statistics.median(abs(g - centre) for g in gaps.values()) if judge else 0.0
    cut = max(tolerance_years, 3.0 * 1.4826 * mad)
    kept: list[Face] = []
    dropped: dict[str, str] = {}
    for f in faces:
        if not _dated(f):
            dropped[f.key] = "no date"
        elif judge and f.key in gaps and abs(gaps[f.key] - centre) > cut:
            dropped[f.key] = f"looks {gaps[f.key] - centre:+.1f} years off its date"
        else:
            kept.append(f)
    return kept, dropped


@dataclasses.dataclass(frozen=True)
class Picked:
    """What `pick` found: the faces in time order, the score, its parts, and each face's own score."""

    faces: list[Face]
    score: float
    parts: dict[str, float]
    face_scores: dict[str, float]


def _one_per_day(faces: Sequence[Face], t: Target, w: Weights) -> list[Face]:
    best: dict[int, Face] = {}
    for f in faces:
        day = int((f.taken_at or 0.0) // SECONDS_PER_DAY)
        if day not in best or face_score(f, t, w) > face_score(best[day], t, w):
            best[day] = f
    return sorted(best.values(), key=lambda f: (f.taken_at or 0.0, f.key))


def pick(
    faces: Sequence[Face],
    n: int,
    *,
    start: float,
    end: float,
    target: Target = Target(),
    weights: Weights = Weights(),
    iters: int = 4000,
    seed: int = 0,
) -> Picked:
    """The best `n` of `faces` taken between the Unix times `start` and `end`: one candidate a day (the best of its day), then a search
    that swaps one chosen picture for an unchosen one, starting from the best picture of each of `n` equal slices of the range. Fewer
    than `n` candidates are all returned."""
    pool = _one_per_day([f for f in faces if f.taken_at is not None and start <= f.taken_at <= end], target, weights)
    by_age = bool(pool) and all(f.age is not None for f in pool)
    lo_pos, hi_pos = _range(pool, start, end, by_age)
    if len(pool) <= n or n < 1:
        chosen = pool[: max(n, 0)]
    else:
        chosen = _best_set(pool, n, lo_pos, hi_pos, target, weights, iters, random.Random(seed), by_age)  # noqa: S311 - a seeded search, not security
    parts = set_parts(chosen, lo_pos, hi_pos, target, weights, by_age)
    chosen = sorted(chosen, key=lambda f: (f.taken_at or 0.0, f.key))
    return Picked(
        chosen,
        set_score(chosen, lo_pos, hi_pos, target, weights),
        parts,
        {f.key: face_score(f, target, weights) for f in chosen},
    )


def _range(pool: Sequence[Face], start: float, end: float, by_age: bool) -> tuple[float, float]:
    """The requested range in the unit `position` uses: years, or (every face having an age) the ages the person had at its two ends, found
    from the pool's own faces by shifting the date difference."""
    if by_age and pool:
        first = min(pool, key=lambda f: f.taken_at or 0.0)
        last = max(pool, key=lambda f: f.taken_at or 0.0)
        if first.age is not None and last.age is not None and first.taken_at is not None and last.taken_at is not None:
            return (
                first.age - (first.taken_at - start) / SECONDS_PER_YEAR,
                last.age + (end - last.taken_at) / SECONDS_PER_YEAR,
            )
    return start / SECONDS_PER_YEAR, end / SECONDS_PER_YEAR


def _best_set(
    pool: list[Face], n: int, lo: float, hi: float, t: Target, w: Weights, iters: int, rng: random.Random, by_age: bool
) -> list[Face]:
    t0 = pool[0].taken_at or 0.0
    slice_s = ((pool[-1].taken_at or 0.0) - t0) / n or 1.0
    first: dict[int, Face] = {}
    for f in pool:
        k = min(n - 1, int(((f.taken_at or 0.0) - t0) / slice_s))
        if k not in first or face_score(f, t, w) > face_score(first[k], t, w):
            first[k] = f
    start = list(first.values())
    spare = [f for f in pool if f not in start]
    start += spare[: n - len(start)]
    index = {id(f): i for i, f in enumerate(pool)}
    begin = [index[id(f)] for f in start]

    def score(s: tuple[int, ...]) -> float:
        return set_score([pool[i] for i in s], lo, hi, t, w, by_age)

    best, _ = anneal_subset(len(pool), n, score, start=begin, iters=iters, rng=rng)
    return [pool[i] for i in best]
