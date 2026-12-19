"""Ranking a whole list by what is likely to appeal, and mixing that with other signals: the shared half of "Recommended" order.

An app has a desirability for each item (0 to 1, from what it knows of the person) and, per request, other signals: how near each item is to
what is playing or was watched (`blend`), how close its title is to the words searched for (`match`, `with_match`), and wants the list in one
order, one group (a channel, a topic) not filling the top (`spread`). These are pure functions on ids and numbers, so Tubes' lists, Flashtap's
questions (a question's desirability mixed with where it sits on a learning path) and any later app rank the same way.

    worth = blend(near, desirability, share=0.6)              # near: id -> cosine (any range; scaled over the list)
    worth = with_match(match(words(q), title), desirability, share=0.5)
    ids = order(spread(scored, groups, penalty=0.05), tie=published)

`choose` (policy.py) draws from a blend with its variety and fatigue rules; `order` is the deterministic list.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence

__all__ = ["average_near", "blend", "match", "order", "spread", "with_match", "words"]


def words(q: str | None) -> list[str]:
    """The words of a search, lower-cased."""
    return [w.lower() for w in (q or "").split()]


def match(query: Sequence[str], title: str | None) -> float:
    """0 to 1: how close a title is to the words searched for (which it contains): 0.4 for each as a whole word, 0.3 for them together in order,
    0.3 for how much of the title they make."""
    if not query:
        return 0.0
    in_title = re.findall(r"\w+", (title or "").lower())
    whole = sum(w in in_title for w in query) / len(query)
    phrase = float(" ".join(query) in " ".join(in_title))
    share = min(1.0, len(query) / len(in_title)) if in_title else 0.0
    return 0.4 * whole + 0.3 * phrase + 0.3 * share


def with_match(closeness: float, desirability: float, share: float = 0.5) -> float:
    """A search's score: `share` of how close the match is and the rest the item's desirability."""
    return share * closeness + (1 - share) * desirability


def blend(similarity: Mapping[str, float], desirability: Mapping[str, float], share: float = 0.6) -> dict[str, float]:
    """A score for each item in `desirability` that mixes its similarity with its own desirability: `share` of the one, the rest of the other.
    Similarity is scaled over the list (the nearest item counts 1, the farthest 0; one not in `similarity` counts as the farthest), so any
    measure, a cosine for one, will do."""
    lo, hi = min(similarity.values(), default=0.0), max(similarity.values(), default=0.0)
    return {
        i: share * ((similarity.get(i, lo) - lo) / (hi - lo) if hi > lo else 1.0) + (1 - share) * d
        for i, d in desirability.items()
    }


def average_near(
    each: Sequence[Mapping[str, float]], skip: set[str] | None = None, copy_above: float | None = None
) -> dict[str, float]:
    """One similarity from several seeds': each item's mean over the seeds, an item missing from a seed's list counting as that list's weakest.
    Seeds' own ids (`skip`), and any item above `copy_above` to some seed (a near copy of what was watched), are left out."""
    if not each:
        return {}
    gone: set[str] = set(skip) if skip else set()
    if copy_above is not None:
        gone |= {i for near in each for i, s in near.items() if s > copy_above}
    floors = [min(near.values()) for near in each]
    every = {i for near in each for i in near} - gone
    return {i: sum(near.get(i, f) for near, f in zip(each, floors, strict=True)) / len(each) for i in every}


def spread(
    scores: Mapping[str, float],
    groups: Mapping[str, str | None],
    penalty: float = 0.05,
    tie: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Scores with `penalty` x k taken off the k-th best item of each group (a channel, a topic), so one group does not fill the top of a list that
    mixes them; the order inside a group is unchanged. `tie` (an item's sort key, the later first) breaks equal scores."""
    seen: dict[str, int] = defaultdict(int)
    out: dict[str, float] = {}
    for i in order(scores, tie):
        g = groups.get(i) or ""
        out[i] = scores[i] - penalty * seen[g]
        seen[g] += 1
    return out


def order(scores: Mapping[str, float], tie: Mapping[str, str] | None = None) -> list[str]:
    """The ids best score first; equal scores go to the greater `tie` key (newer, say), then by id."""
    ids = sorted(scores)
    if tie:
        ids.sort(key=lambda i: tie.get(i, ""), reverse=True)
    ids.sort(key=lambda i: scores[i], reverse=True)
    return ids
