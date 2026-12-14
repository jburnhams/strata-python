"""The decision engine's choosing: eligibility, the fixed rule, the uniform slice and its chances, slates, the fixed
order, and a decision made again from its record."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pytest

from strata_python.recommend import (
    Activity,
    Considered,
    Decision,
    Preset,
    decayed_exposure,
    decide,
    replay,
    utility,
    worth,
)

PLAIN = Preset("test@1", slice_share=0.0)


def offer(activities: list[Activity], id: str = "s:0", preset: Preset = PLAIN, **kw: Any) -> Decision:
    return decide(activities, preset=preset, id=id, person="p1", surface="play", at=10.0, **kw)


def test_the_score_is_acceptance_times_what_it_is_worth_to_do() -> None:
    a = Activity("a", desirability=0.7, accept=0.82)
    assert utility(a, PLAIN) == pytest.approx(0.82 * 1.7)
    assert worth(Activity("b", fulfilment=0.5, cost=0.2), PLAIN) == pytest.approx(0.5 * 1.5 - 0.2)  # the prior
    assert utility(a, Preset("v", desirability_weight=0)) == pytest.approx(0.82)


def test_the_best_eligible_activity_is_offered_and_the_rest_are_explained() -> None:
    acts = [Activity("hard", desirability=1.0), Activity("mid", desirability=0.6), Activity("stop", rest=True)]
    d = offer(acts, rules={"prerequisite": lambda a: a.id != "hard", "never": lambda a: a.id != "stop"})
    assert [o.activity for o in d.offered] == ["mid"]
    assert d.offered[0].propensity == 1.0
    assert d.method == "rule"
    assert d.rest == ("stop",)  # rest is not filtered, not scored, always beside the pick
    by = {c.id: c for c in d.candidates}
    assert by["hard"].set_aside == "prerequisite"
    assert by["hard"].score is None
    assert by["stop"].set_aside is None
    assert by["stop"].score is None


def test_nothing_eligible_leaves_only_rest() -> None:
    d = offer([Activity("a"), Activity("stop", rest=True)], rules={"closed": lambda a: False})
    assert d.offered == ()
    assert d.rest == ("stop",)


def test_ties_go_by_the_fixed_order_then_the_id() -> None:
    d = offer([Activity("b"), Activity("a"), Activity("c", order=-1)], mode="rank")
    assert [o.activity for o in d.offered] == ["c", "a", "b"]


def test_the_uniform_slice_draws_from_the_shortlist_with_the_chances_it_records() -> None:
    acts = [Activity(x, desirability=v) for x, v in (("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.1))]
    preset = Preset("v", slice_share=0.3, shortlist=3)
    seen: Counter[str] = Counter()
    chances: dict[str, float] = {}
    n = 4000
    for i in range(n):
        d = offer(acts, id=f"s:{i}", preset=preset)
        seen[d.offered[0].activity] += 1
        chances[d.offered[0].activity] = d.offered[0].propensity
    assert chances == pytest.approx({"a": 0.8, "b": 0.1, "c": 0.1})
    assert "d" not in seen  # outside the shortlist: never drawn
    assert {k: v / n for k, v in seen.items()} == pytest.approx(chances, abs=0.025)


def test_a_temperature_varies_a_single_pick_and_records_the_chances_it_drew_with() -> None:
    acts = [Activity(x, desirability=v) for x, v in (("a", 0.9), ("b", 0.8), ("c", 0.5))]
    preset = Preset("v", temperature=0.1, slice_share=0.2, shortlist=2)
    seen: Counter[str] = Counter()
    chances: dict[str, float] = {}
    n = 4000
    for i in range(n):
        d = offer(acts, id=f"s:{i}", preset=preset)
        seen[d.offered[0].activity] += 1
        chances[d.offered[0].activity] = d.offered[0].propensity
        assert replay(Decision.from_json(d.to_json())) == d
    # softmax of the scores 1.9, 1.8, 1.5 at 0.1 is 0.7214, 0.2654, 0.0132
    assert chances == pytest.approx({"a": 0.6771, "b": 0.3123, "c": 0.0106}, abs=1e-3)
    assert sum(chances.values()) == pytest.approx(1.0)
    assert {k: v / n for k, v in seen.items()} == pytest.approx(chances, abs=0.025)
    assert len(offer(acts, preset=preset, mode="rank").offered) == 3  # a ranking stays in score order


def test_an_apps_own_score_replaces_the_rule_and_a_temperature_draws_in_its_units() -> None:
    acts = [Activity("a", utility=7.0, desirability=0.0, accept=0.1), Activity("b", utility=5.0, desirability=1.0)]
    d = offer(acts, preset=Preset("v", temperature=2.0, slice_share=0.0))
    # softmax of 7 and 5 at 2 is 0.7311 and 0.2689; the rule would have preferred b
    assert {c.id: c.chance for c in d.candidates} == pytest.approx({"a": 0.7311, "b": 0.2689}, abs=1e-4)
    assert replay(Decision.from_json(d.to_json())) == d
    with pytest.raises(ValueError, match="utility must be finite"):
        Activity("x", utility=float("inf"))


def test_what_was_shown_lately_gives_way_to_the_rest_even_if_it_scores_highest() -> None:
    now = 1000.0
    hit = Activity("hit", desirability=1.0, exposure=decayed_exposure([now - 60, now - 120, now - 3600], now, 600))
    other = Activity("other", desirability=0.3)
    assert [o.activity for o in offer([hit, other], preset=Preset("v", slice_share=0.0)).offered] == ["hit"]
    d = offer([hit, other], preset=Preset("v", slice_share=0.0, fatigue=1.0))
    assert [o.activity for o in d.offered] == ["other"]
    assert next(c.exposure for c in d.candidates if c.id == "hit") == pytest.approx(hit.exposure)
    assert replay(Decision.from_json(d.to_json())) == d
    # an app's own utility is its own to discount
    own = Activity("own", utility=5.0, exposure=9.0)
    assert utility(own, Preset("v", fatigue=1.0)) == 5.0


def test_a_sample_is_distinct_picks_each_with_its_own_chance_and_replays() -> None:
    acts = [Activity(f"a{i}", desirability=i / 10) for i in range(6)]
    preset = Preset("v", temperature=0.3, slice_share=0.2)
    firsts: Counter[str] = Counter()
    n = 3000
    for i in range(n):
        d = offer(acts, id=f"s:{i}", preset=preset, mode="sample", size=4)
        got = [o.activity for o in d.offered]
        assert len(set(got)) == 4
        assert all(0 < o.propensity <= 1 for o in d.offered)
        firsts[got[0]] += 1
    # the first pick's chance is the candidate's recorded chance
    chances = {c.id: c.chance for c in d.candidates}
    assert sum(chances.values()) == pytest.approx(1.0)
    assert d.offered[0].propensity == pytest.approx(chances[d.offered[0].activity])
    assert {k: v / n for k, v in firsts.items()} == pytest.approx(chances, abs=0.03)
    assert replay(Decision.from_json(d.to_json())) == d
    assert len(offer(acts, mode="sample", size=99).offered) == 6


def test_a_samples_later_picks_have_the_conditional_chance_they_record() -> None:
    acts = [Activity("a", desirability=0.9), Activity("b", desirability=0.6), Activity("c", desirability=0.2)]
    preset = Preset("v", temperature=0.4, slice_share=0.3)
    seen: Counter[tuple[str, str]] = Counter()
    firsts: Counter[str] = Counter()
    conditional: dict[tuple[str, str], float] = {}
    n = 6000
    for i in range(n):
        o = offer(acts, id=f"s:{i}", preset=preset, mode="sample", size=2).offered
        seen[o[0].activity, o[1].activity] += 1
        firsts[o[0].activity] += 1
        conditional[o[0].activity, o[1].activity] = o[1].propensity
    for (first, second), p in conditional.items():
        assert seen[first, second] / firsts[first] == pytest.approx(p, abs=0.04)


def test_the_slice_of_a_sample_stays_in_the_shortlist() -> None:
    acts = [Activity(f"a{i}", desirability=i / 10) for i in range(6)]
    preset = Preset("v", temperature=1e6, slice_share=1.0, shortlist=2)  # only the slice decides
    d = offer(acts, preset=preset, mode="sample", size=2)
    assert {c.id: c.chance for c in d.candidates if c.chance} == pytest.approx({"a5": 0.5, "a4": 0.5})
    assert {o.activity for o in d.offered} <= {"a5", "a4"} | {"a3", "a2"}  # the second step's shortlist is what is left


def test_an_own_score_is_kept_across_replay_wherever_it_was_given() -> None:
    acts = [Activity("a", utility=7.0, desirability=0.0, accept=0.1), Activity("b", utility=5.0, desirability=1.0)]
    rest = Activity("stop", rest=True, utility=2.0)
    aside = Activity("x", utility=3.0)
    d = offer([*acts, rest, aside], rules={"no": lambda a: a.id != "x"}, preset=Preset("v", temperature=2.0))
    assert d.candidates[2].own is True
    assert d.candidates[2].score is None
    assert d.candidates[3].own is True
    assert replay(Decision.from_json(d.to_json())) == d
    fixed = offer(acts, adaptive=False)
    assert replay(Decision.from_json(fixed.to_json())) == fixed


def test_a_record_from_before_own_was_kept_replays_by_its_logged_scores() -> None:
    acts = [Activity("a", utility=7.0, desirability=0.0, accept=0.1), Activity("b", utility=5.0, desirability=1.0)]
    d = offer(acts, preset=Preset("v", temperature=2.0, slice_share=0.0))
    old = Decision.from_json(d.to_json().replace('"own": true', '"own": null'))
    assert all(c.own is None for c in old.candidates)
    assert replay(old) == old  # the rule would have scored a at 0.1 and flipped the pick


def test_a_sample_does_not_fill_with_one_group_when_the_group_counts_as_shown() -> None:
    big = [Activity(f"big{i}", desirability=0.9, group="big") for i in range(5)]
    small = [Activity("small", desirability=0.5, group="small")]
    plain = Preset("v", slice_share=0.0)
    assert [o.activity for o in offer([*big, *small], preset=plain, mode="sample", size=3).offered] == [
        "big0",
        "big1",
        "big2",
    ]
    spread = Preset("v", slice_share=0.0, fatigue=1.0, group_exposure=1.0)
    got = [o.activity for o in offer([*big, *small], preset=spread, mode="sample", size=3).offered]
    assert "small" in got
    assert replay(offer([*big, *small], preset=spread, mode="sample", size=3)).offered[0].activity == got[0]


def test_the_discount_never_helps_a_loss_and_applies_in_a_slate_too() -> None:
    preset = Preset("v", slice_share=0.0, fatigue=1.0)
    losing = Activity("shown", fulfilment=0.0, cost=2.0, exposure=2.0)
    cheaper = Activity("fresh", fulfilment=0.0, cost=1.0)
    assert utility(losing, preset) < -2.0  # worse than undiscounted, not better
    assert [o.activity for o in offer([losing, cheaper], preset=preset).offered] == ["fresh"]
    hit, other = Activity("hit", desirability=1.0, exposure=2.0), Activity("other", desirability=0.3)
    assert [o.activity for o in offer([hit, other], preset=preset, mode="slate", size=1).offered] == ["other"]
    own = Activity("own", utility=3.0, exposure=5.0)  # an app's own score is not discounted in a slate either
    assert [o.activity for o in offer([own, other], preset=preset, mode="slate", size=1).offered] == ["own"]


def test_a_record_from_before_exposure_was_kept_replays_as_it_was() -> None:
    d = offer([Activity("a"), Activity("b")])
    old = Decision.from_json(d.to_json().replace('"exposure": 0.0', '"exposure": null'))
    assert all(c.exposure is None for c in old.candidates)
    assert replay(old) == old


def test_positional_considered_arguments_keep_the_meaning_they_had() -> None:
    c = Considered("a", None, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, False, {}, "g", 0.25)
    assert (c.group, c.chance, c.exposure) == ("g", 0.25, None)


def test_a_showing_counts_less_as_it_ages() -> None:
    assert decayed_exposure([], 100.0, 60) == 0.0
    assert decayed_exposure([100.0], 100.0, 60) == pytest.approx(1.0)
    assert decayed_exposure([40.0], 100.0, 60) == pytest.approx(0.5)
    assert decayed_exposure([40.0, 100.0, 160.0], 100.0, 60) == pytest.approx(2.5)  # a future one counts as now
    with pytest.raises(ValueError, match="half_life_s"):
        decayed_exposure([1.0], 2.0, 0)


def test_positional_arguments_keep_the_meaning_they_had() -> None:
    a = Activity("a", 0.7, 0.82, 0.5, 0.1)
    assert (a.desirability, a.accept, a.fulfilment, a.cost, a.utility) == (0.7, 0.82, 0.5, 0.1, None)


def test_the_slice_is_shared_by_group_then_by_member_and_every_chance_is_recorded() -> None:
    acts = [Activity(f"s{i}", utility=1.0, group="small") for i in range(1)] + [
        Activity(f"b{i}", utility=1.0, group="big") for i in range(3)
    ]
    preset = Preset("v", temperature=1e6, slice_share=1.0, shortlist=None)  # only the slice decides
    seen: Counter[str] = Counter()
    n = 6000
    for i in range(n):
        d = offer(acts, id=f"s:{i}", preset=preset)
        seen[d.offered[0].activity] += 1
    chances = {c.id: c.chance for c in d.candidates}
    assert chances == pytest.approx({"s0": 0.5, "b0": 1 / 6, "b1": 1 / 6, "b2": 1 / 6})
    assert sum(c for c in chances.values() if c is not None) == pytest.approx(1.0)
    assert {k: v / n for k, v in seen.items()} == pytest.approx(chances, abs=0.025)
    assert [c.chance for c in offer([*acts, Activity("r", rest=True)], preset=PLAIN).candidates][-1] is None


def test_with_no_shortlist_the_slice_reaches_every_eligible_activity() -> None:
    acts = [Activity(f"a{i}", desirability=i / 10) for i in range(8)]
    d = offer(acts, preset=Preset("v", slice_share=1.0, shortlist=None))
    assert {c.id: c.chance for c in d.candidates} == pytest.approx(dict.fromkeys((a.id for a in acts), 1 / 8))


def test_a_slate_is_valued_as_a_whole_with_a_none_option() -> None:
    # The two most worth doing are rarely taken; the best pair to show holds one that is likely to be.
    acts = [
        Activity("worthy", desirability=1.0, accept=0.1),
        Activity("worthier", desirability=1.0, accept=0.12),
        Activity("liked", desirability=0.2, accept=0.9),
    ]
    d = offer(acts, mode="slate", size=2)
    assert {o.activity for o in d.offered} == {"worthier", "liked"}
    assert [o.position for o in d.offered] == [0, 1]
    assert all(o.propensity == 1.0 for o in d.offered)
    places = {tuple(o.activity for o in offer(acts, id=f"s:{i}", mode="slate", size=2).offered) for i in range(40)}
    assert len(places) == 2  # the same pair, in either order


def test_a_slate_sliced_gives_every_shortlisted_activity_its_chance_of_being_shown() -> None:
    acts = [Activity(f"a{i}", desirability=i / 10, accept=0.5) for i in range(6)]
    preset = Preset("v", slice_share=0.5, shortlist=4)
    seen: Counter[str] = Counter()
    n = 4000
    chances: dict[str, float] = {}
    for i in range(n):
        for o in offer(acts, id=f"s:{i}", preset=preset, mode="slate", size=2).offered:
            seen[o.activity] += 1
            chances[o.activity] = o.propensity
    assert chances == pytest.approx({"a5": 0.75, "a4": 0.75, "a3": 0.25, "a2": 0.25})
    assert {k: v / n for k, v in seen.items()} == pytest.approx(chances, abs=0.03)


def test_a_long_slate_from_many_is_built_greedily() -> None:
    acts = [Activity(f"a{i:02}", desirability=i / 40, accept=0.5) for i in range(30)]
    d = offer(acts, mode="slate", size=6)  # 593,775 combinations
    assert {o.activity for o in d.offered} == {f"a{i}" for i in range(24, 30)}


def test_more_places_than_activities_offers_what_there_is() -> None:
    assert len(offer([Activity("a")], mode="slate", size=3).offered) == 1


def test_a_single_pick_asks_for_one_whatever_size_says() -> None:
    assert len(offer([Activity("a"), Activity("b")], size=2).offered) == 1


def test_switched_off_it_follows_the_fixed_order_and_keeps_no_profile() -> None:
    acts = [
        Activity("second", desirability=1.0, order=2, features={"mechanic": "tap"}),
        Activity("first", desirability=0.0, accept=0.1, order=1),
    ]
    d = offer(acts, adaptive=False, preset=Preset("v", slice_share=1.0))
    assert d.method == "fixed-order"
    assert [o.activity for o in d.offered] == ["first"]
    assert d.offered[0].propensity == 1.0
    assert all(c.score is None and c.accept is None and c.desirability is None for c in d.candidates)
    assert all(c.features == {} for c in d.candidates)


@pytest.mark.parametrize("mode", ["single", "slate", "rank"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_a_decision_is_made_again_from_its_record(mode: str, adaptive: bool) -> None:
    acts = [Activity(x, desirability=0.5, accept=0.5, order=i, features={"n": i}) for i, x in enumerate("abcde")]
    acts.append(Activity("stop", rest=True))
    d = offer(
        acts,
        preset=Preset("v", slice_share=0.5),
        mode=mode,
        size=2,
        adaptive=adaptive,
        rules={"not-e": lambda a: a.id != "e"},
        snapshot="2026-01-01",
        presentation="chosen",
    )
    back = Decision.from_json(d.to_json())
    assert back == d
    assert replay(back) == d
    assert json.loads(d.to_json())["snapshot"] == "2026-01-01"


def test_the_record_keeps_the_features_as_they_were_when_it_decided() -> None:
    recent = ["a"]
    d = offer([Activity("x", features={"recent": recent, "pair": (1, 2)})])
    recent.append("b")
    assert d.candidates[0].features == {"recent": ["a"], "pair": [1, 2]}
    assert replay(Decision.from_json(d.to_json())) == d


@pytest.mark.parametrize("value", [object(), float("nan"), {1, 2}])
def test_a_feature_the_log_could_not_keep_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="features must be JSON"):
        Activity("x", features={"v": value})


def test_in_a_slate_a_slim_chance_still_beats_none_at_all() -> None:
    acts = [Activity("never", accept=0.0, desirability=1.0), Activity("possible", accept=1e-7, desirability=0.0)]
    assert [o.activity for o in offer(acts, mode="slate", size=1).offered] == ["possible"]


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Activity("a", accept=1.5),
        lambda: Activity("a", fulfilment=-0.1),
        lambda: Activity("a", desirability=float("nan")),
        lambda: Activity("a", cost=float("inf")),
        lambda: Preset("v", slice_share=2),
        lambda: Preset("v", shortlist=0),
        lambda: Preset("v", temperature=-1),
        lambda: Preset("v", fatigue=-1),
        lambda: Preset("v", group_exposure=-1),
        lambda: Activity("a", exposure=-1),
        lambda: Preset("v", desirability_weight=-1),
        lambda: offer([Activity("a"), Activity("a")]),
        lambda: offer([Activity("a")], size=0),
        lambda: offer([Activity("a", desirability=1, cost=-1)], preset=Preset("v", 1e308, 1e308, temperature=0.1)),
    ],
)
def test_values_off_their_scale_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="must be"):
        bad()
