import random

import pytest

from strata_python.games import maze


def seeded(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311


# A T: along from the west, then north to a dead end or south to another.
T = ("#####", "###.#", "#...#", "###.#", "#####")


@pytest.mark.parametrize("winding", [0.0, 0.5, 1.0])
def test_a_carved_maze_has_one_way_between_any_two_rooms(winding: float) -> None:
    grid = maze.carve(5, seeded(3), winding=winding)
    rooms = maze.rooms(5)
    assert len(grid) == 11
    assert all(len(row) == 11 for row in grid)
    assert all(maze.shortest_path(grid, rooms[0], room) for room in rooms)
    # A tree of 25 rooms has 24 passages, so there is only ever one way.
    assert sum(row.count(".") for row in grid) == 25 + 24


def test_the_same_seed_carves_the_same_maze() -> None:
    assert maze.carve(4, seeded(7)) == maze.carve(4, seeded(7))


def test_a_maze_too_small_to_have_a_way_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        maze.carve(1, seeded(1))


def test_opening_walls_adds_that_many_ways_and_no_more_than_there_are() -> None:
    grid = maze.carve(4, seeded(2))
    floor = sum(row.count(".") for row in grid)
    assert sum(row.count(".") for row in maze.open_walls(grid, 2, seeded(1))) == floor + 2
    every = maze.open_walls(grid, 999, seeded(1))
    assert sum(row.count(".") for row in every) == 16 + 24


def test_ways_round_what_is_shut() -> None:
    assert maze.shortest_path(T, (1, 2), (3, 1)) == [(1, 2), (2, 2), (3, 2), (3, 1)]
    assert maze.shortest_path(T, (1, 2), (3, 1), shut={(3, 2)}) is None
    assert maze.shortest_path(T, (1, 2), (1, 2)) == [(1, 2)]


def test_dead_ends_are_the_rooms_with_one_way_out() -> None:
    grid = ["#####", "#...#", "#.#.#", "#.#.#", "#####"]
    assert maze.dead_ends(grid, 2) == [(1, 3), (3, 3)]


def test_only_a_split_is_a_choice_and_the_way_just_come_is_not_one() -> None:
    walk = [(1, 2), (2, 2), (3, 2), (3, 1)]
    assert maze.choices(T, walk, "east") == [((3, 2), "left", 2)]
    # Coming north out of the bottom arm, the same place offers north and west.
    assert maze.choices(T, [(3, 3), (3, 2), (2, 2)], "north") == [((3, 2), "left", 2)]


def test_turns_and_headings() -> None:
    assert [maze.turn("west", to) for to in maze.HEADINGS] == ["right", "back", "left", "ahead"]
    assert maze.heading((1, 1), (1, 0)) == "north"
    with pytest.raises(ValueError, match="not beside"):
        maze.heading((1, 1), (3, 1))


@pytest.mark.parametrize(
    ("size", "aim"),
    [(3, maze.Aim(choices=1)), (5, maze.Aim(choices=3, length=20)), (5, maze.Aim(choices=2, loops=2))],
)
def test_a_designed_maze_is_what_was_aimed_at(size: int, aim: maze.Aim) -> None:
    made = maze.design(size, aim, seeded(5), iters=1500)
    assert made.error == 0
    assert made.choices == aim.choices
    assert made.walk == maze.shortest_path(made.grid, made.start, made.goal)
    assert len(maze.neighbours(made.grid, made.goal)) == 1
    assert sum(row.count(".") for row in made.grid) == 2 * size * size - 1 + aim.loops
    if aim.length is not None:
        assert len(made.walk) - 1 == aim.length


def test_the_same_seed_designs_the_same_maze() -> None:
    aim = maze.Aim(choices=2)
    assert maze.design(4, aim, seeded(9), iters=200) == maze.design(4, aim, seeded(9), iters=200)


def test_a_maze_with_no_walls_left_is_left_alone() -> None:
    made = maze.design(2, maze.Aim(choices=0, loops=4), seeded(1), iters=50)
    assert sum(row.count(".") for row in made.grid) == 8


def test_a_design_ends_at_a_dead_end_even_at_the_cost_of_the_aim() -> None:
    for seed in range(20):
        made = maze.design(4, maze.Aim(choices=2, length=3), seeded(seed), iters=200)
        assert len(maze.neighbours(made.grid, made.goal)) == 1


def test_a_design_needs_two_rooms_a_side() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        maze.design(1, maze.Aim(choices=0), seeded(1))


def test_a_design_holds_the_goal_to_a_dead_end_with_no_search_at_all() -> None:
    for seed in range(20):
        made = maze.design(4, maze.Aim(choices=1), seeded(seed), iters=0)
        assert len(maze.neighbours(made.grid, made.goal)) == 1


def test_an_exact_design_with_no_dead_end_has_no_error() -> None:
    made = [maze.design(2, maze.Aim(choices=1, loops=1), seeded(seed)) for seed in range(20)]
    assert any(one.error == 0 and len(maze.neighbours(one.grid, one.goal)) > 1 for one in made)


def test_there_is_no_way_from_a_shut_start_or_a_wall() -> None:
    grid = maze.carve(2, seeded(1))
    assert maze.shortest_path(grid, (1, 1), (1, 1), shut={(1, 1)}) is None
    assert maze.shortest_path(grid, (0, 0), (1, 1)) is None
    assert maze.shortest_path(grid, (9, 9), (1, 1)) is None


def test_a_walker_with_no_way_out_faces_nowhere() -> None:
    with pytest.raises(ValueError, match="no open way"):
        maze.facing(["#.#", "###"], (1, 0))
