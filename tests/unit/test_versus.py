import random

import pytest

from strata_python import versus as V

C = ("a", "b", "c")


def play(candidates, prefer, seed, *, lean=1.0, tie=0.0, max_votes=400):
    """A person who picks `prefer` over anything with chance 0.85, and between equals leans left by `lean`."""
    rng = random.Random(seed)  # noqa: S311
    votes: list[V.Cast] = []
    race = V.Race(candidates, max_votes=max_votes)
    while not (st := race.state(guess=False)).finished:
        x, y = V.order(st, rng)[0]
        a, b = (x, y) if rng.random() < 0.5 else (y, x)
        p = 0.85 if a == prefer else 0.15 if b == prefer else 0.5
        odds = p / (1 - p) * lean
        w = "tie" if rng.random() < tie else "a" if rng.random() < odds / (1 + odds) else "b"
        votes.append(V.Cast(f"p{len(votes)}", a, b, w))
        race.add(votes[-1])
    return st, votes


def test_a_clear_favourite_wins_and_the_losers_leave_with_their_reason():
    st, votes = play(C, "c", 1)
    assert st.finished == "winner"
    assert st.winner == "c"
    assert st.alive == ("c",)
    assert set(st.out) == {"a", "b"}
    assert all(o.best == "c" for o in st.out.values())
    assert all(o.share < 0.5 for o in st.out.values())
    assert st == V.state(C, votes, max_votes=400)  # replaying gives the same, so an undone vote is just left out
    before = V.state(C, votes[:10])
    assert not before.finished
    assert before.votes_left is not None
    assert before.votes_left > 0


@pytest.mark.parametrize("lean", [1.0, 4.0])
def test_equal_candidates_do_not_get_a_winner_however_hard_the_person_leans(lean):
    assert sum(play(C, None, s, lean=lean, max_votes=150)[0].winner is not None for s in range(40)) <= 2


def test_same_answers_end_it_as_no_difference():
    st, _ = play(C, None, 2, tie=1.0, max_votes=2000)
    assert st.finished == "no difference"
    assert st.winner is None
    assert len(st.alive) == 3
    assert st.votes < 200


def test_it_stops_at_the_vote_limit_and_ignores_what_is_not_a_vote():
    junk = [V.Cast("p", "a", "b", "skip"), V.Cast("p", "a", "a", "a"), V.Cast("p", "a", "z", "a")]
    assert V.state(C, junk).votes == 0
    assert V.state(C, junk).votes_left is None
    st, _ = play(C, None, 3, max_votes=20)
    assert st.finished == "out of votes"
    assert st.votes == 20
    with pytest.raises(ValueError, match="two"):
        V.state(["a", "a"], [])


def test_the_next_pair_differs_visibly_is_fresh_and_spreads_over_scenes():
    items = [
        V.Item("p1", {("a", "b"): 5.0, ("a", "c"): 0.0}, "walk"),
        V.Item("p2", {("a", "b"): 5.0}, "walk"),
        V.Item("p3", {("a", "b"): 5.0}, "party"),
        V.Item("p4", {("a", "b"): 0.5}, "beach"),
    ]
    rng = random.Random(0)  # noqa: S311
    votes = [V.Cast("p1", "a", "b", "tie")]
    seen = {V.next_pair(V.state(("a", "b"), votes), items, votes, rng, visible=1.0) for _ in range(50)}
    assert seen == {("p3", "a", "b"), ("p3", "b", "a")}  # the fresh scene, both sides, never the faint pair
    for name in ("p2", "p3"):
        votes.append(V.Cast(name, "b", "a", "tie"))
    assert V.next_pair(V.state(("a", "b"), votes), items, votes, rng, visible=1.0) is None
    done, more = play(C, "c", 1)
    assert V.next_pair(done, items, more, rng) is None
