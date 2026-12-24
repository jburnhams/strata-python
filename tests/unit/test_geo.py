import pytest

from strata_python import geo


def test_distance_and_length():
    assert geo.distance_m((51, 0), (52, 0)) == pytest.approx(111_195, rel=0.001)
    assert geo.path_length_m([(51, 0), (52, 0), (51, 0)]) == pytest.approx(222_390, rel=0.001)
    assert geo.path_length_m([]) == 0
    assert geo.bounds([]) is None
    assert geo.bounds([(2, 3), (1, 4)]) == ((1, 3), (2, 4))


def test_simplify_keeps_the_corners_only():
    path = [(51.0, 0.0), (51.001, 0.0), (51.002, 0.0), (51.002, 0.001), (51.002, 0.002)]
    assert geo.simplify(path, 5) == [(51.0, 0.0), (51.002, 0.0), (51.002, 0.002)]
    assert geo.simplify(path, 0) == path
    loop = [(51.0, 0.0), (51.01, 0.0), (51.0, 0.0)]
    assert geo.simplify(loop, 5) == loop
    assert geo.simplify([(1, 1)], 5) == [(1, 1)]


def test_cluster_groups_around_the_heaviest():
    points = [(51.0, 0.0), (51.0005, 0.0), (51.1, 0.0), (70.0, 0.0), (70.0, 0.002)]
    home, *others = geo.cluster(points, 150, [10, 1, 2, 1, 1])
    assert (sorted(home.members), home.weight) == ([0, 1], 11)
    assert 51.0 < home.at[0] < 51.0001
    assert [sorted(c.members) for c in others] == [[2], [3, 4]]
    assert [c.members for c in geo.cluster(points[:2], 10)] == [[0], [1]]
    with pytest.raises(ValueError, match="positive"):
        geo.cluster(points, 0)


def test_the_date_line_and_the_pole_are_like_anywhere_else():
    across = [(10.0, 179.9999), (10.0, -179.9999)]
    (one,) = geo.cluster(across, 100)
    assert abs(one.at[1]) == pytest.approx(180, abs=0.001)
    assert len(geo.cluster([(89.9999, 0.0), (89.9999, 180.0)], 100)) == 1
    path = [(0.0, 179.999), (0.0, 180.0), (0.0, -179.999)]
    assert geo.simplify(path, 5) == [path[0], path[-1]]


def test_cluster_weights_and_edges():
    assert geo.cluster([], 100) == []
    near_both = [(51.0, 0.0), (51.002, 0.0), (51.0012, 0.0)]  # 222 m apart, the third nearer the second
    assert [c.members for c in geo.cluster(near_both, 150, [3, 2, 1])] == [[0], [1, 2]]
    (nothing,) = geo.cluster([(51.0, 0.0), (51.0005, 0.0)], 150, [0, 0])
    assert (nothing.at, nothing.weight) == ((51.0, 0.0), 0)
    for points, radius, weights in (([(0, 0)], float("nan"), None), ([(0, 0)], 1, [1, 2]), ([(0, 0)], 1, [-1])):
        with pytest.raises(ValueError, match="must"):
            geo.cluster(points, radius, weights)
