"""strata_python.montage: placing a face in the frame, scoring a set, the date check and the search."""

import math
import random

import pytest

from strata_python import montage as m

DAY = m.SECONDS_PER_DAY
YEAR = m.SECONDS_PER_YEAR
T0 = 1_000_000_000.0


def face(
    key: str,
    when: float,
    *,
    iod: float = 80.0,
    w: float = 2000,
    h: float = 1500,
    cx: float = 1000,
    cy: float = 700,
    **kw,
) -> m.Face:
    kps = (
        (cx - iod / 2, cy),
        (cx + iod / 2, cy),
        (cx, cy + iod * 0.6),
        (cx - iod * 0.35, cy + iod),
        (cx + iod * 0.35, cy + iod),
    )
    box = (cx - iod, cy - iod, cx + iod, cy + iod * 1.5)
    return m.Face(key=key, taken_at=when, box=box, kps=kps, width=w, height=h, **kw)


def test_alignment_levels_the_eye_line_and_puts_the_eyes_on_their_marks():
    t = m.Target(512, 512, 0.5, 0.4, 0.28)
    f = face("a", T0, iod=143.36)  # 0.28 * 512 = 143.36: no scaling
    a = m.alignment(f, t)
    assert a.scale == pytest.approx(1.0)
    assert a.rotation_deg == pytest.approx(0.0)
    assert a.native == 1.0
    # a face turned 20 degrees in the picture: the transform turns it back
    ang = math.radians(20)
    tilted = m.Face(
        key="b",
        taken_at=T0,
        box=(0, 0, 10, 10),
        kps=((900.0, 700.0), (900.0 + 143.36 * math.cos(ang), 700.0 + 143.36 * math.sin(ang)), (1, 1), (2, 2), (3, 3)),
        width=2000,
        height=1500,
    )
    b = m.alignment(tilted, t)
    assert b.rotation_deg == pytest.approx(-20.0)
    assert b.scale == pytest.approx(1.0)
    # the mapped eye middle lands on the target (256, 204.8)
    ex, ey = m.eyes(tilted)
    c, s = math.cos(math.radians(b.rotation_deg)), math.sin(math.radians(b.rotation_deg))
    assert (b.scale * (c * ex - s * ey) + b.tx, b.scale * (s * ex + c * ey) + b.ty) == pytest.approx(
        (256.0, 204.8), abs=0.01
    )


def test_coverage_falls_when_the_face_is_near_the_edge_and_native_when_it_is_small():
    t = m.Target()
    centred = m.alignment(face("a", T0, iod=120), t)
    edge = m.alignment(face("b", T0, iod=120, cx=60, cy=60), t)
    assert centred.coverage == 1.0
    assert edge.coverage < 0.6
    small = m.alignment(face("c", T0, iod=40), t)
    assert small.native == pytest.approx(40 / (0.28 * 512))
    assert small.scale > 3
    assert (
        m.alignment(m.Face("z", T0, (0, 0, 1, 1), ((5, 5), (5, 5), (5, 5), (5, 5), (5, 5)), 100, 100)).coverage == 0.0
    )


def test_a_big_frontal_clean_face_outscores_a_small_turned_one():
    good = face("g", T0, iod=200, yaw=2, pitch=1, quality=0.9)
    bad = face("b", T0, iod=30, yaw=35, pitch=10, quality=0.2)
    assert m.face_score(good) > 0.9 > 0.5 > m.face_score(bad)
    assert 0.0 <= m.face_score(face("n", T0)) <= 1.0  # no quality reading: the others count


def test_evenness_prefers_ages_spread_over_the_range():
    assert m.evenness([0.5, 1.5, 2.5, 3.5], 0, 4) == pytest.approx(1.0)
    assert m.evenness([0.1, 0.2, 0.3, 0.4], 0, 4) < 0.4
    assert m.evenness([], 0, 4) == 0.0
    assert m.evenness([1.0], 2, 2) == 1.0


def test_set_parts_reward_alike_sets_and_penalise_one_day_twice():
    even = [face(f"a{i}", T0 + i * 100 * DAY, luma=0.5, warmth=0.1) for i in range(4)]
    mixed = [face(f"b{i}", T0 + i * 100 * DAY, yaw=40.0 * (i % 2), luma=0.2 + 0.2 * i) for i in range(4)]
    lo, hi = T0 / YEAR, (T0 + 400 * DAY) / YEAR
    assert m.set_parts(even, lo, hi)["alike"] > m.set_parts(mixed, lo, hi)["alike"]
    twice = [face("x", T0), face("y", T0 + 3600)]
    assert m.set_parts(twice, lo, hi)["alike"] < m.set_parts([face("x", T0), face("y", T0 + 2 * DAY)], lo, hi)["alike"]
    assert m.set_parts([], lo, hi) == {"face": 0.0, "ages": 0.0, "alike": 0.0}
    assert m.set_score([], lo, hi) == 0.0
    assert m.set_score(even, lo, hi, w=m.Weights(face=0, ages=0, alike=0)) == 0.0


def test_date_outliers_drop_dates_the_face_disagrees_with():
    faces = [
        face(
            f"f{i}",
            T0 + i * 200 * DAY,
            age=5.0 + i * 0.5,
            est_age=5.0 + i * 0.5 + 0.4 + random.Random(i).uniform(-0.3, 0.3),  # noqa: S311,
        )
        for i in range(10)
    ]
    faces.append(face("wrong", T0 + 50 * DAY, age=6.0, est_age=19.0))  # a scan dated years too early
    faces.append(m.Face(**{**face("undated", T0).__dict__, "taken_at": None}))
    kept, dropped = m.date_outliers(faces)
    assert set(dropped) == {"wrong", "undated"}
    assert "years off" in dropped["wrong"]
    assert dropped["undated"] == "no date"
    assert len(kept) == 10
    old = face("old", -315_619_200.0, age=60.0, est_age=60.2)  # January 1960 is a date
    assert "old" not in m.date_outliers([*faces[:10], old])[1]
    few, none = m.date_outliers(faces[:3])  # too few readings to judge: nothing is dropped for age
    assert len(few) == 3
    assert none == {}


def test_pick_spreads_over_the_range_and_prefers_good_faces():
    rng = random.Random(7)  # noqa: S311
    faces = []
    for i in range(120):  # a face every 10 days over about 3.3 years; every fourth is small and turned
        poor = i % 4 == 0
        faces.append(
            face(
                f"p{i}",
                T0 + i * 10 * DAY,
                iod=30 if poor else rng.uniform(100, 160),
                yaw=35 if poor else rng.uniform(-5, 5),
                age=2.0 + i * 10 / 365.25,
            )
        )
    end = T0 + 1200 * DAY
    got = m.pick(faces, 12, start=T0, end=end, seed=3, iters=1500)
    assert len(got.faces) == 12
    assert got.faces == sorted(got.faces, key=lambda f: f.taken_at)
    assert all(not f.key.startswith("p") or int(f.key[1:]) % 4 != 0 for f in got.faces)  # no poor ones
    span = got.faces[-1].taken_at - got.faces[0].taken_at
    assert span > 0.75 * 1200 * DAY
    assert got.parts["ages"] > 0.75
    again = m.pick(faces, 12, start=T0, end=end, seed=3, iters=1500)
    assert [f.key for f in again.faces] == [f.key for f in got.faces]
    assert again.score == got.score
    assert set(got.face_scores) == {f.key for f in got.faces}


def test_pick_edge_cases():
    faces = [face("a", T0), face("b", T0 + 2 * DAY), face("c", T0 + 400 * DAY)]
    assert [f.key for f in m.pick(faces, 5, start=T0, end=T0 + 500 * DAY).faces] == [
        "a",
        "b",
        "c",
    ]  # fewer than asked: all
    assert m.pick(faces, 0, start=T0, end=T0 + 500 * DAY).faces == []
    only = m.pick(faces, 5, start=T0 + 300 * DAY, end=T0 + 500 * DAY)  # the range cuts
    assert [f.key for f in only.faces] == ["c"]
    one_day = [face("x", T0 + 10, iod=60), face("y", T0 + 3600, iod=150)]  # same day: the better one only
    assert [f.key for f in m.pick(one_day, 2, start=T0, end=T0 + DAY).faces] == ["y"]
    undated_age = [face(f"u{i}", T0 + i * 30 * DAY) for i in range(8)]  # no ages: the range is dates
    assert len(m.pick(undated_age, 4, start=T0, end=T0 + 240 * DAY, iters=300).faces) == 4


def test_undated_faces_do_not_set_the_age_bias_and_a_part_aged_pool_uses_dates():
    five = [face(f"d{i}", T0 + i * 50 * DAY, age=20.0, est_age=20.0) for i in range(5)]
    undated = [
        m.Face(**{**face(f"u{i}", T0).__dict__, "taken_at": None, "age": 0.0, "est_age": 20.0}) for i in range(6)
    ]
    kept, dropped = m.date_outliers([*five, *undated])
    assert [f.key for f in kept] == [f.key for f in five]
    assert set(dropped) == {f.key for f in undated}
    # an age on only some faces must not change what the others mean: dates decide for the whole pool
    mixed = [face(f"m{i}", T0 + i * 10 * DAY, age=11.0 + i if i % 2 else None) for i in range(10)]
    plain = [face(f"m{i}", T0 + i * 10 * DAY) for i in range(10)]
    a = m.pick(mixed, 4, start=T0, end=T0 + 100 * DAY, seed=2, iters=200)
    b = m.pick(plain, 4, start=T0, end=T0 + 100 * DAY, seed=2, iters=200)
    assert [f.key for f in a.faces] == [f.key for f in b.faces]
    assert a.score == pytest.approx(b.score)
