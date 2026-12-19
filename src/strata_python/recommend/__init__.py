"""One decision engine for what to offer next: the shared half of every recommender in the strata apps.

    from strata_python.recommend import Activity, Preset, decide
    from strata_python.recommend.store import DecisionLog, recommend_tables   # the [db] extra

    d = decide(
        [Activity("counting", desirability=0.8), Activity("shapes", desirability=0.4), Activity("stop", rest=True)],
        preset=Preset("home@1"),
        id=f"{session}:{seq}", person=person, surface="play", at=time.time(),
        rules={"prerequisite": lambda a: ready(a.id)},
    )
    d = log.record(d)            # before it is shown; a retried request gets the first decision back
    show(d.offered, d.rest)
    log.observe(d.id, "fulfilled", activity=d.offered[0].activity, value=1.0, at=time.time())

The app owns what an activity is, which are allowed (`rules`), what they are worth (`desirability`) and any predictions
(`accept`, `fulfilment`); this package owns the choosing and the record of it. The first version is a fixed rule on
purpose: a learned model joins only once it beats the rule, and can only be judged from decisions that were logged with
their candidates and chances from the first day.

The words are the `recommending` glossary's (https://github.com/jburnhams/taxonomies, `domains/recommending`).
"""

from __future__ import annotations

from strata_python.recommend import rank
from strata_python.recommend.model import Activity, Considered, Decision, Offered, Preset
from strata_python.recommend.policy import decayed_exposure, decide, replay, utility, worth

__all__ = [
    "Activity",
    "Considered",
    "Decision",
    "Offered",
    "Preset",
    "decayed_exposure",
    "decide",
    "rank",
    "replay",
    "utility",
    "worth",
]
