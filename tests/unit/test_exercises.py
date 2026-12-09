"""The checkers for the exercise components: each verdict, each named near miss, and the scene rules."""

import pytest

from strata_python import exercises as ex
from strata_python.exercises import Circle, Polygon, Rect, Verdict, World


def test_in_region_shapes_and_edges() -> None:
    assert ex.in_region((0.5, 0.5), Rect(0, 0, 1, 1))
    assert ex.in_region((1, 1), Rect(1, 1, 0, 0))  # the edge counts, corners in either order
    assert not ex.in_region((1.1, 0.5), Rect(0, 0, 1, 1))
    assert ex.in_region((0.3, 0.4), Circle(0.5, 0.5, 0.25))
    assert not ex.in_region((0.9, 0.9), Circle(0.5, 0.5, 0.25))
    tri = Polygon(((0, 0), (1, 0), (0, 1)))
    assert ex.in_region((0.2, 0.2), tri)
    assert ex.in_region((0.5, 0.5), tri)  # on the long edge
    assert not ex.in_region((0.8, 0.8), tri)
    with pytest.raises(ValueError, match="three points"):
        ex.in_region((0, 0), Polygon(((0, 0), (1, 1))))


def test_check_hotspot() -> None:
    regions = {"wales": Rect(0.2, 0.5, 0.4, 0.8), "england": Rect(0.4, 0.3, 0.7, 0.9)}
    assert ex.check_hotspot((0.3, 0.6), regions, "wales").correct
    assert ex.check_hotspot((0.5, 0.6), regions, "wales") == Verdict(False, 0.0, "other:england")
    assert ex.check_hotspot((0.9, 0.1), regions, "wales").reason == "outside"
    with pytest.raises(ValueError, match="no region"):
        ex.check_hotspot((0, 0), regions, "scotland")


def test_check_labels() -> None:
    key = {"arm": "a", "leg": "l", "head": "h"}
    assert ex.check_labels(dict(key), key).correct
    assert ex.check_labels({"arm": "a", "leg": "h", "head": "l"}, key) == Verdict(False, 1 / 3, "swapped")
    assert ex.check_labels({"arm": "a"}, key).reason == "missing"
    assert ex.check_labels({"arm": "a", "leg": "x", "head": "x"}, key).reason is None
    assert not ex.check_labels({**key, "tail": "t"}, key).correct  # a label that is not in the key


def test_check_order() -> None:
    assert ex.check_order([1, 2, 3], [1, 2, 3]).correct
    assert ex.check_order([3, 2, 1], [1, 2, 3]).reason == "reversed"
    assert ex.check_order([1, 3, 2, 4], [1, 2, 3, 4]).reason == "adjacent_swap"
    assert ex.check_order([2, 1, 4, 3], [1, 2, 3, 4]).reason is None
    assert ex.check_order([1, 2], [1, 2, 3]).reason == "missing"
    assert ex.check_order([1, 2, 3, 4], [1, 2, 3]).reason == "extra"


def test_check_cycle() -> None:
    key = ["spring", "summer", "autumn", "winter"]
    assert ex.check_cycle(["summer", "autumn", "winter", "spring"], key).correct  # rotated is the same ring
    assert not ex.check_cycle(["summer", "autumn", "winter", "spring"], key, anchor=True).correct
    assert ex.check_cycle(key, key, anchor=True).correct
    assert ex.check_cycle(["winter", "autumn", "summer", "spring"], key).reason == "reversed"
    assert ex.check_cycle(["spring", "winter", "autumn", "summer"], key, anchor=True).reason == "reversed"
    swapped = ex.check_cycle(["spring", "autumn", "summer", "winter"], key)
    assert swapped.reason is None
    assert 0 < swapped.score < 1
    assert ex.check_cycle(["spring"], key).reason == "missing"
    assert ex.check_cycle([*key, "x"], key).reason == "extra"
    assert ex.check_cycle(["a", "b", "c", "d"], key) == Verdict(False, 0.0)
    with pytest.raises(ValueError, match="different"):
        ex.check_cycle([1, 1], [1, 1])


def test_check_counts() -> None:
    key = {"red": 3, "blue": 5, "green": 2}
    assert ex.check_counts(dict(key), key).correct
    assert ex.check_counts({"red": 4, "blue": 5, "green": 2}, key) == Verdict(False, 2 / 3, "off_by_one")
    assert ex.check_counts({"red": 5, "blue": 3, "green": 2}, key).reason == "swapped"
    assert ex.check_counts({"red": 3, "blue": 5}, key).reason == "missing_category"
    assert ex.check_counts({**key, "pink": 1}, key).reason == "extra_category"
    assert ex.check_counts({**key, "pink": 0}, key).correct  # an empty extra bar is no mistake
    assert ex.check_counts({"red": 9, "blue": 9, "green": 9}, key).reason is None


WORLD = World(width=4, height=3, start=(0, 0), heading="east", goal=(3, 0))


def test_run_moves_turns_and_repeats() -> None:
    r = ex.run(WORLD, [("repeat", 3, ["forward"])])
    assert r.end == (3, 0)
    assert r.reached_goal
    assert r.outcome == "finished"
    assert r.path == ((0, 0), (1, 0), (2, 0), (3, 0))
    turned = ex.run(WORLD, ["right", "forward", "forward", "left", "left", "left", "left"])
    assert turned.end == (0, 2)
    assert turned.heading == "south"


def test_run_walls_hazards_and_limits() -> None:
    walled = World(4, 1, (0, 0), "east", (3, 0), walls=frozenset({(2, 0)}))
    bumped = ex.run(walled, [("repeat", 3, ["forward"])])
    assert bumped.end == (1, 0)
    assert bumped.bumps == 2
    assert not bumped.reached_goal
    pit = World(4, 1, (0, 0), "east", (3, 0), hazards=frozenset({(1, 0)}))
    fell = ex.run(pit, [("repeat", 3, ["forward"])])
    assert fell.outcome == "fell"
    assert fell.end == (1, 0)
    assert ex.run(WORLD, [("repeat", 100, [("repeat", 100, ["left"])])], max_steps=50).outcome == "too_long"
    assert ex.run(WORLD, [("repeat", 100, ["left"])], max_steps=50).outcome == "too_long"
    off = ex.run(WORLD, ["left", "forward"])  # north of the top row
    assert off.end == (0, 0)
    assert off.bumps == 1


def test_run_if() -> None:
    wall = World(4, 1, (0, 0), "east", (3, 0), walls=frozenset({(2, 0)}))
    program = [("repeat", 3, [("if", "blocked", ["left"], ["forward"])])]
    assert ex.run(wall, program).heading == "west"  # the north turn faces the grid edge, which is blocked too
    on_goal = [("repeat", 3, ["forward"]), ("if", "on_goal", ["right"], ["left"])]
    assert ex.run(WORLD, on_goal).heading == "south"
    assert ex.run(WORLD, [("repeat", 2, [("if", "on_goal", ["right"], [("repeat", 1, ["forward"])])])]).end == (2, 0)
    assert ex.run(wall, [("if", "blocked", [], ["forward"]), ("if", "blocked", ["right"], [])]).heading == "south"


@pytest.mark.parametrize(
    "step", ["jump", ("repeat", -1, []), ("repeat", 2, "x"), ("if", "sunny", [], []), ("if", "blocked", [], "x"), 7]
)
def test_run_refuses_a_malformed_step(step: object) -> None:
    with pytest.raises(ValueError, match=r"bad|unknown"):
        ex.run(WORLD, [step])


def test_world_validates() -> None:
    with pytest.raises(ValueError, match="at least one"):
        World(0, 1, (0, 0), "east", (0, 0))
    with pytest.raises(ValueError, match="heading"):
        World(1, 1, (0, 0), "up", (0, 0))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="outside"):
        World(2, 2, (0, 0), "east", (5, 5))


def test_check_run() -> None:
    assert ex.check_run(WORLD, [("repeat", 3, ["forward"])]).correct
    short = ex.check_run(WORLD, ["forward"])
    assert short.reason == "short"
    assert short.score == pytest.approx(1 / 3)
    assert (
        ex.check_run(WORLD, ["left", "forward"]).reason == "wrong_way"
        or ex.check_run(WORLD, ["left", "forward"]).reason == "short"
    )
    assert ex.check_run(WORLD, [("repeat", 5, ["forward"])]).correct  # bumping the end wall does not move it
    over = World(5, 1, (0, 0), "east", (2, 0))
    assert ex.check_run(over, [("repeat", 4, ["forward"])]).reason == "overshot"
    back = ex.check_run(WORLD, ["right", "right", "forward"])
    assert back.reason == "wrong_way"
    away = World(4, 1, (1, 0), "east", (0, 0))
    assert ex.check_run(away, ["forward"]).reason == "wrong_way"
    pit = World(4, 1, (0, 0), "east", (3, 0), hazards=frozenset({(1, 0)}))
    assert ex.check_run(pit, ["forward"]).reason == "fell"
    assert ex.check_run(WORLD, [("repeat", 2000, ["left"])]).reason == "too_long"
    assert ex.check_run(World(1, 1, (0, 0), "east", (0, 0)), []).correct
    assert ex.check_run(World(2, 1, (0, 0), "east", (1, 0)), []).score == 0.0


def test_check_prediction() -> None:
    program = [("repeat", 3, ["forward"])]
    assert ex.check_prediction(WORLD, program, (3, 0)).correct
    assert ex.check_prediction(WORLD, program, (2, 0)).reason == "one_step_out"
    assert ex.check_prediction(WORLD, program, (0, 0)).reason == "stopped_early"
    assert ex.check_prediction(WORLD, program, (2, 2)) == Verdict(False, 0.0)


def test_check_beat() -> None:
    # 120 bpm is a tap every 500 ms
    steady = [1000, 1500, 2010, 2490]
    assert ex.check_beat(steady, 120, 4, 50).correct
    assert ex.check_beat([100, 600, 1100, 1600], 120, 4, 50, start_ms=0).reason == "late"
    assert ex.check_beat([-100, 400, 900, 1400], 120, 4, 50, start_ms=0).reason == "early"
    assert ex.check_beat([0, 420, 800, 1150], 120, 4, 50).reason == "rushing"
    assert ex.check_beat([0, 580, 1200, 1830], 120, 4, 50).reason == "dragging"
    assert ex.check_beat([0, 500], 120, 4, 50) == Verdict(False, 0.5, "too_few")
    assert ex.check_beat([0, 500, 1000, 1500, 2000], 120, 4, 50).reason == "too_many"
    assert ex.check_beat([], 120, 4, 50).reason == "too_few"
    with pytest.raises(ValueError, match="positive"):
        ex.check_beat([0], 0, 4, 50)


def test_grids() -> None:
    target = [[1, 0, 0], [1, 1, 0]]
    assert ex.check_copy([[1, 0, 0], [1, 1, 0]], target).correct
    assert ex.check_copy([[0, 0, 1], [0, 1, 1]], target).reason == "mirrored"
    assert ex.check_copy([[1, 1, 0], [1, 0, 0]], target).reason == "mirrored"
    assert ex.check_copy([[0, 0, 0], [0, 0, 0]], target).reason is None
    assert ex.check_copy([[1, 0]], target).reason == "wrong_size"
    square = [[1, 0], [1, 1]]
    assert ex.check_copy([[1, 1], [1, 0]], square).reason == "mirrored"
    assert ex.check_copy([[1, 1], [1, 0], [0, 0]], target).reason == "rotated"  # a quarter turn, so a different size
    assert ex.check_copy([[0, 1, 1], [0, 0, 1]], target).reason == "rotated"  # a half turn
    assert ex.check_copy([[0, 0], [0, 1], [1, 1]], target).reason == "rotated"  # the other quarter turn
    assert ex.check_copy([], [[1]]).reason == "wrong_size"
    assert ex.check_symmetry([[1, 0, 1], [2, 5, 2]], "vertical").correct
    assert ex.check_symmetry([[1, 2], [1, 2]], "horizontal").correct
    bad = ex.check_symmetry([[1, 0, 0], [2, 5, 2]], "vertical")
    assert bad.reason == "not_symmetric"
    assert bad.score == pytest.approx(4 / 6)


def test_check_extreme() -> None:
    assert ex.check_extreme(1, [200, 800, 400], "highest").correct
    assert ex.check_extreme(0, [200, 800, 400], "highest").reason == "opposite"
    assert ex.check_extreme(2, [200, 800, 400], "highest").reason is None
    assert ex.check_extreme(0, [200, 800, 400], "lowest").correct
    assert ex.check_extreme(1, [200, 800, 400], "lowest").reason == "opposite"


def test_scene_rules() -> None:
    assert ex.floats(0.5)
    assert not ex.floats(7.8)
    assert not ex.floats(1.0)
    assert ex.floats(1.0, fluid=1.2)
    assert ex.attracted("Steel")
    assert not ex.attracted("aluminium")
    assert not ex.attracted("wood")
    low, side = ex.shadow(30, 1.0, "left")
    high, _ = ex.shadow(60, 1.0, "left")
    assert low > high
    assert side == "right"
    assert ex.shadow(45, 2.0, "right") == (pytest.approx(2.0), "left")
    with pytest.raises(ValueError, match="horizon"):
        ex.shadow(0, 1, "left")
    assert ex.plant_outcome(2, 2) == "thrives"
    assert ex.plant_outcome(1, 2) == "thrives"
    assert ex.plant_outcome(1, 1) == "weak"
    assert ex.plant_outcome(2, 0) == "weak"
    assert ex.plant_outcome(0, 0) == "dies"
    with pytest.raises(ValueError, match="0, 1 or 2"):
        ex.plant_outcome(3, 0)


def test_a_run_that_stops_inside_an_if_stops() -> None:
    pit = World(4, 1, (0, 0), "east", (3, 0), hazards=frozenset({(1, 0)}))
    r = ex.run(pit, [("if", "blocked", [], ["forward", "forward"]), "forward"])
    assert r.outcome == "fell"
    assert r.end == (1, 0)


def test_check_polygon() -> None:
    tri = [(0, 0), (3, 0), (0, 3)]
    assert ex.check_polygon(tri, tri).correct
    assert ex.check_polygon([(3, 0), (0, 3), (0, 0)], tri).correct  # another start corner
    assert ex.check_polygon([(0, 0), (0, 3), (3, 0)], tri).correct  # the other way round
    shifted = [(1, 1), (4, 1), (1, 4)]
    moved = ex.check_polygon(shifted, tri)
    assert (moved.correct, moved.reason) == (False, "shifted")
    assert ex.check_polygon(shifted, tri, anywhere=True).correct
    assert ex.check_polygon([(1, 4), (4, 1), (1, 1)], tri, anywhere=True).correct
    assert ex.check_polygon([(0, 0), (3, 0)], tri).reason == "too_few"
    assert ex.check_polygon([(0, 0), (3, 0), (0, 0)], tri).reason == "too_few"
    four = ex.check_polygon([(0, 0), (3, 0), (3, 3), (0, 3)], tri)
    assert four.reason == "wrong_count"
    assert four.score == pytest.approx(1.0)
    wrong = ex.check_polygon([(0, 0), (3, 0), (1, 3)], tri)
    assert (wrong.correct, wrong.reason) == (False, None)
    assert wrong.score == pytest.approx(2 / 3)


def test_an_empty_repeat_is_bounded() -> None:
    r = ex.run(WORLD, [("repeat", 10**9, []), ("repeat", 3, ["forward"])])
    assert r.reached_goal


def test_beat_origin_is_the_earliest_tap_even_if_unsorted() -> None:
    assert ex.check_beat([1000.0, 500.0, 0.0], 120, 3, 50).correct


def test_extreme_rejects_an_index_outside_the_values() -> None:
    for bad in (-1, 3):
        with pytest.raises(ValueError, match="chosen"):
            ex.check_extreme(bad, [1.0, 2.0, 3.0], "highest")
