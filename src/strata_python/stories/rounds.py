"""Round items derived from a story by code, and the matrix of which rounds a story can feed. Standard library only.

The model writes the story (sentences, events, entities, relations, quantities, wrong-answer seeds); everything a
round needs beyond that is derived here, so a round is never a second thing to write and an answer key cannot drift
from the story:

    item = order_item(story)              # cards in a shuffled order, key = the event ids in story order
    check_order(placed_ids, item.key)     # strata_python.exercises judges the answer

    matrix(story)                         # one Cell per round type: can it be built from this story, and why not
    check_matrix(story, claimed=["order", "route"])   # problems where a claimed cell cannot build

Each derivation raises `CannotBuild` with the first thing missing, and every `Item` names the sentences that are its
evidence (`evidence`), so a wrong answer can replay the clue sentence. Shuffles take a `seed` (`random.Random`), so the
same story and seed give the same item and a decision log can replay it.

The matrix is data: `ROUND_TYPES` rows of (id, family, interaction, needs, levels, skills). `needs` are affordance tags
that `affordances(story)` computes from the story's events, entities, relations, quantities, facts and seeds, never
kept by hand. `check_matrix` is the "claimed cell cannot build" check: it fails when a row's tags say a story can feed
it but its derivation raises, or the other way round, so the tags and the code cannot disagree unnoticed. A model may
propose tags for a story (a `tag-story` role); only a tag code can verify counts.
"""

from __future__ import annotations

import difflib
import random
import re
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from strata_python.stories.model import Entity, Event, Fact, Quantity, Relation, Sentence, Story, change_words

__all__ = [
    "BLANK",
    "HELD_OUT",
    "ORDINALS",
    "ROUND_TYPES",
    "CannotBuild",
    "Card",
    "Cell",
    "FactCover",
    "Item",
    "RoundType",
    "affordances",
    "cause_item",
    "change_item",
    "check_matrix",
    "clue_item",
    "compare_item",
    "count_item",
    "coverage",
    "derive_all",
    "difference_item",
    "first_item",
    "fix_item",
    "gap_item",
    "hook_skills",
    "matrix",
    "order_item",
    "ordinal_item",
    "problem_fix_item",
    "route_item",
    "scene_item",
    "sum_item",
    "true_false_item",
    "who_item",
]


_T = TypeVar("_T")


class CannotBuild(ValueError):
    """The story lacks something the round needs; the message says what."""


@dataclass(frozen=True)
class Card:
    """One thing to pick, order or place: an id the answer is given in, the words on it and an optional picture."""

    id: str
    text: str
    picture: str | None = None


@dataclass(frozen=True)
class Item:
    """A derived round item. `key` by round: order, route: ids in order; first, who, compare: `(id,)`; scene: object id
    to target id; cause: `((cause event, effect event), ...)`; count: the number; true/false: the bool."""

    round: str
    prompt: str
    cards: tuple[Card, ...]
    key: Any
    evidence: tuple[str, ...]
    targets: tuple[Card, ...] = ()  # scene: where objects go; cause: the effects to match


# ---- reading the story ----------------------------------------------------------------------------------------------


def _entity(story: Story, id: str | None) -> Entity | None:
    return next((e for e in story.entities if e.id == id), None)


def _name(story: Story, id: str | None) -> str:
    e = _entity(story, id)
    return e.name if e else ""


def _plural(story: Story, id: str | None) -> str:
    """What a count asks about: the entity's plural when it has one (biscuit, biscuits), else its name as written."""
    e = _entity(story, id)
    return (e.plural or e.name) if e else ""


def _say(story: Story, ev: Event) -> str:
    """The words on an event's card: its caption, else actor, action and object."""
    if ev.caption:
        return ev.caption
    return " ".join(x for x in (_name(story, ev.actor), ev.action, _name(story, ev.object)) if x)


def _card(story: Story, ev: Event) -> Card:
    obj = _entity(story, ev.object) or _entity(story, ev.actor)
    return Card(ev.id, _say(story, ev), obj.picture if obj else None)


def _in_turn(story: Story) -> list[Event]:
    """Events in story order, the first of each sentence only: two events in one sentence cannot be told apart by it."""
    index = {s.id: i for i, s in enumerate(story.sentences)}
    seen: set[str] = set()
    out: list[Event] = []
    for ev in sorted(story.events, key=lambda e: index.get(e.sentence, 10**6)):
        if ev.sentence not in seen:
            seen.add(ev.sentence)
            out.append(ev)
    return out


def _shuffled(items: Sequence[_T], seed: int) -> list[_T]:
    """`items` in a seeded order that is not the given one (when there is more than one thing to shuffle)."""
    out = list(items)
    rng = random.Random(seed)  # noqa: S311 - a seeded shuffle of cards, not a secret
    for _ in range(20):
        rng.shuffle(out)
        if len(out) < 2 or out != list(items):
            break
    return out


def _counts(story: Story) -> list[Quantity]:
    return [q for q in story.quantities if q.kind == "count" and _entity(story, q.entity)]


def _positions(story: Story) -> list[Relation]:
    return [
        r for r in story.relations if r.kind in ("position", "contains") and _entity(story, r.a) and _entity(story, r.b)
    ]


def _causes(story: Story) -> list[Relation]:
    ids = {e.id for e in story.events}
    return [r for r in story.relations if r.kind == "cause" and r.a in ids and r.b in ids and r.a != r.b]


def _places(story: Story) -> list[tuple[str, Event]]:
    seen: dict[str, Event] = {}
    for ev in _in_turn(story):
        if ev.place and _entity(story, ev.place) and ev.place not in seen:
            seen[ev.place] = ev
    return list(seen.items())


def _actors(story: Story) -> list[Event]:
    return [ev for ev in _in_turn(story) if (e := _entity(story, ev.actor)) is not None and e.kind == "character"]


def _swappable(story: Story) -> list[tuple[str, str, str]]:
    """(fact id, true text, false text): a fact whose first `must_say` phrase is in its text and has a wrong answer."""
    seeds = {s.fact: s for s in story.seeds}
    out: list[tuple[str, str, str]] = []
    for f in story.facts:
        seed = seeds.get(f.id)
        if seed and seed.wrong and f.must_say and f.must_say[0] in f.text:
            out.append((f.id, f.text, f.text.replace(f.must_say[0], seed.wrong[0], 1)))
    return out


ORDINALS = ("first", "second", "third", "fourth", "fifth")
BLANK = "beep"  # what a gap says for the missing word: a short sound that is not a word of any story


@dataclass(frozen=True)
class Swap:
    """A fact and one wrong answer that differ in one short stretch the fact's evidence sentence holds, so that
    sentence can be blanked (`gap_item`) or changed (`fix_item`) without guessing. `right` and `wrong` are the two
    stretches in lower case, `sentence` the id of the sentence `right` is found in."""

    fact: str
    right: str
    wrong: str
    sentence: str


def _edge(word: str) -> str:
    """A word as written, without the punctuation around it (a hyphen or apostrophe inside it, or a minus before it,
    stays): the spelling a card shows and a sentence is changed to."""
    return word.strip(".,;:!?\"'()\u2018\u2019\u201c\u201d")


def _bare(word: str) -> str:
    return _edge(word).lower()


def _word_in(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


def _swap_word(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text, count=1, flags=re.IGNORECASE)


def _swaps(story: Story) -> list[Swap]:
    """Each (fact, wrong answer) pair whose difference is at most two words, found by comparing the fact's text with
    the wrong answer (a whole wrong sentence) or, when the wrong answer is only the words that change, by replacing
    the fact's first `must_say` phrase with it, and that the evidence sentence says in the right words."""
    text_of = {s.id: s.text for s in story.sentences}
    seeds = {x.fact: x for x in story.seeds}
    out: list[Swap] = []
    for f in story.facts:
        seed = seeds.get(f.id)
        if not (seed and seed.wrong):
            continue
        a = f.text.split()
        for w in seed.wrong:
            b = w.split()
            ops = [
                op
                for op in difflib.SequenceMatcher(None, [_bare(x) for x in a], [_bare(x) for x in b]).get_opcodes()
                if op[0] != "equal"
            ]
            if len(ops) == 1 and ops[0][0] == "replace" and ops[0][2] - ops[0][1] <= 2 and ops[0][4] - ops[0][3] <= 2:
                right = " ".join(_edge(x) for x in a[ops[0][1] : ops[0][2]])
                wrong = " ".join(_edge(x) for x in b[ops[0][3] : ops[0][4]])
            elif f.must_say and f.must_say[0] in f.text and len(b) <= 2 and len(f.must_say[0].split()) <= 2:
                right = " ".join(_edge(x) for x in f.must_say[0].split())
                wrong = " ".join(_edge(x) for x in b)
            else:
                continue
            if not right or not wrong or right.lower() == wrong.lower():
                continue
            sid = next((e for e in f.evidence if _word_in(right, text_of.get(e, ""))), None)
            if sid is not None:
                out.append(Swap(f.id, right, wrong, sid))
    return out


def _clue_facts(story: Story) -> list[Fact]:
    """Facts one sentence of three or more words states, in a story with two other sentences to tap instead."""
    text_of = {s.id: s.text for s in story.sentences}
    if len(story.sentences) < 3:
        return []
    return [
        f
        for f in story.facts
        if f.kind != "order" and len(f.evidence) == 1 and len(text_of.get(f.evidence[0], "").split()) >= 3
    ]


def _long_sentences(story: Story, besides: str) -> list[Sentence]:
    return [s for s in story.sentences if s.id != besides and len(s.text.split()) >= 3]


# ---- the derivations ------------------------------------------------------------------------------------------------


def order_item(story: Story, *, n: int = 4, seed: int = 0) -> Item:
    """Put-in-order: up to `n` events from different sentences as cards in a shuffled order; the key is their ids in
    story order."""
    evs = _in_turn(story)
    if len(evs) < 3:
        raise CannotBuild("needs three events in different sentences")
    chosen = evs[: max(3, n)]
    cards = tuple(_shuffled([_card(story, e) for e in chosen], seed))
    return Item("order", "Put these in the order they happened.", cards, tuple(e.id for e in chosen), _ev(chosen))


def first_item(story: Story, *, seed: int = 0) -> Item:
    """Which-first: the earliest and latest events from different sentences; the key is the earlier one."""
    evs = _in_turn(story)
    if len(evs) < 2:
        raise CannotBuild("needs two events in different sentences")
    pair = [evs[0], evs[-1]]
    cards = tuple(_shuffled([_card(story, e) for e in pair], seed))
    return Item("first", "Which happened first?", cards, (pair[0].id,), _ev(pair))


def scene_item(story: Story) -> Item:
    """Scene board: where each thing goes, from the story's position and contains relations (object id to the id of the
    thing it is in, on or by). The prompt is the relations' own prepositions, so the board says what the story said."""
    rels = _positions(story)
    if len(rels) < 2:
        raise CannotBuild("needs two position or contains relations between its entities")
    cards = tuple(Card(r.a, _name(story, r.a), (_entity(story, r.a) or Entity("", "object", "")).picture) for r in rels)
    targets = tuple(Card(t, _name(story, t)) for t in dict.fromkeys(r.b for r in rels))
    key = {r.a: r.b for r in rels}
    if len(key) != len(rels):
        raise CannotBuild("a thing is placed in two places")
    return Item("scene", "Put each thing where the story put it.", cards, key, _sentences_of(story, [r.a for r in rels]),
                targets)  # fmt: skip


def route_item(story: Story, *, seed: int = 0) -> Item:
    """Route: the places the events happen in, in order of first visit (at least three)."""
    places = _places(story)
    if len(places) < 3:
        raise CannotBuild("needs events in three different places")
    cards = tuple(_shuffled([Card(p, _name(story, p)) for p, _ in places], seed))
    return Item(
        "route", "Show where they went, in order.", cards, tuple(p for p, _ in places), _ev([e for _, e in places])
    )


def count_item(story: Story, *, seed: int = 0) -> Item:
    """How many: the first count quantity, with the key and wrong answers one or two away (never below zero)."""
    qs = _counts(story)
    if not qs:
        raise CannotBuild("needs a count quantity")
    q = qs[0]
    value = int(q.value)
    near = [v for v in (value + 1, value - 1, value + 2, value - 2) if v >= 0 and v != value][:3]
    cards = tuple(Card(str(v), str(v)) for v in _shuffled([value, *near], seed))
    return Item("count", f"How many {_name(story, q.entity)}?", cards, value, (q.sentence,) if q.sentence else ())


def hook_skills(story: Story, subject: str | None = None) -> tuple[str, ...]:
    """The curriculum node ids the story's subject hooks give evidence on (those of `subject` only, when named), each
    once, in the order the hooks list them. A pool for a maths or science round asks for these, so a story woven into
    a subject is chosen for it rather than any story that happens to have a number in it."""
    out: list[str] = []
    for h in story.hooks:
        if subject is None or h.subject == subject:
            out.extend(sk for sk in h.skills if sk not in out)
    return tuple(out)


def _sum_pair(story: Story) -> tuple[Quantity, Quantity] | None:
    """Two counts of the same thing, each at least one, that add to twenty or fewer (small enough to hold in mind)."""
    qs = _counts(story)
    return next(
        (
            (a, b)
            for i, a in enumerate(qs)
            for b in qs[i + 1 :]
            if a.entity == b.entity
            and float(a.value).is_integer()
            and float(b.value).is_integer()
            and a.value >= 1
            and b.value >= 1
            and a.value + b.value <= 20
        ),
        None,
    )


def sum_item(story: Story, *, seed: int = 0) -> Item:
    """How many altogether: two counts of the same thing added, with wrong answers one or two away, plus the larger
    of the two alone (what a child who stops after one count says). Never below zero or equal to the key."""
    pair = _sum_pair(story)
    if pair is None:
        raise CannotBuild("needs two counts of the same thing that add to twenty or fewer")
    a, b = pair
    total = int(a.value) + int(b.value)
    wrong: list[int] = []
    for v in (max(int(a.value), int(b.value)), total + 1, total - 1, total + 2, total - 2):
        if v >= 0 and v != total and v not in wrong:
            wrong.append(v)
    cards = tuple(Card(str(v), str(v)) for v in _shuffled([total, *wrong[:3]], seed))
    return Item(
        "sum",
        f"How many {_plural(story, a.entity)} altogether?",
        cards,
        total,
        tuple(dict.fromkeys(q.sentence for q in pair if q.sentence)),  # one sentence once, as `_ev` does
    )


def _difference_pair(story: Story) -> tuple[Quantity, Quantity] | None:
    """Two counts of different things with different whole numbers, each at least one and twenty or fewer: the larger
    first, so the gap is how many more there are of it. Counts scoped to different owners (`of`) are never paired, and a
    thing counted twice is ambiguous, so neither of its counts is used."""
    qs = [q for q in _counts(story) if sum(1 for r in _counts(story) if r.entity == q.entity) == 1]
    for i, a in enumerate(qs):
        for b in qs[i + 1 :]:
            if (
                a.entity != b.entity
                and a.of == b.of
                and float(a.value).is_integer()
                and float(b.value).is_integer()
                and a.value != b.value
                and min(a.value, b.value) >= 1
                and max(a.value, b.value) <= 20
            ):
                return (a, b) if a.value > b.value else (b, a)
    return None


def difference_item(story: Story, *, seed: int = 0) -> Item:
    """How many more: two counted things with different numbers; the key is the gap. Wrong answers are one or two
    away and the smaller count itself (what a child who reads off one number says), never below zero or the key."""
    pair = _difference_pair(story)
    if pair is None:
        raise CannotBuild("needs two counts of different things with different whole numbers up to twenty")
    more, fewer = pair
    gap = int(more.value) - int(fewer.value)
    wrong: list[int] = []
    for v in (int(fewer.value), gap + 1, gap - 1, gap + 2, gap - 2):
        if v >= 0 and v != gap and v not in wrong:
            wrong.append(v)
    cards = tuple(Card(str(v), str(v)) for v in _shuffled([gap, *wrong[:3]], seed))
    return Item(
        "difference",
        f"How many more {_plural(story, more.entity)} than {_plural(story, fewer.entity)}?",
        cards,
        gap,
        tuple(dict.fromkeys(q.sentence for q in pair if q.sentence)),
    )


def compare_item(story: Story) -> Item:
    """More or fewer: two counted things with different numbers; the key is the one there are more of."""
    qs = _counts(story)
    pair = next(
        ((a, b) for i, a in enumerate(qs) for b in qs[i + 1 :] if a.value != b.value and a.entity != b.entity), None
    )
    if pair is None:
        raise CannotBuild("needs two counts of different things with different numbers")
    a, b = pair
    cards = (Card(a.entity, _name(story, a.entity)), Card(b.entity, _name(story, b.entity)))
    more = a if a.value > b.value else b
    return Item(
        "compare", "Which are there more of?", cards, (more.entity,), tuple(q.sentence for q in pair if q.sentence)
    )


def who_item(story: Story) -> Item:
    """Who did it: the first event with a character as its actor, choosing among the story's characters (at most four)."""
    acts = _actors(story)
    chars = [e for e in story.entities if e.kind == "character"]
    if not acts or len(chars) < 2:
        raise CannotBuild("needs an event with a character as its actor and two characters")
    ev = acts[0]
    others = [c for c in chars if c.id != ev.actor][:3]
    who = _entity(story, ev.actor)
    assert who is not None  # noqa: S101 - `_actors` checked it
    cards = tuple(Card(c.id, c.name, c.picture) for c in [who, *others])
    what = " ".join(x for x in (ev.action, _name(story, ev.object)) if x)
    return Item("who", f"Who {what}?", cards, (who.id,), _ev([ev]))


def cause_item(story: Story, *, seed: int = 0) -> Item:
    """Cause and effect pairs: each cause relation joins a cause event to its effect; the board matches them (at least
    two, so there is something to match)."""
    rels = _causes(story)
    if len(rels) < 2:
        raise CannotBuild("needs two cause relations between its events")
    by_id = {e.id: e for e in story.events}
    causes = tuple(_card(story, by_id[r.a]) for r in rels)
    effects = tuple(_shuffled([_card(story, by_id[r.b]) for r in rels], seed))
    key = tuple((r.a, r.b) for r in rels)
    return Item("cause", "Match each cause to what it made happen.", causes, key,
                _ev([by_id[r.a] for r in rels] + [by_id[r.b] for r in rels]), effects)  # fmt: skip


def _fix_others(story: Story, problem: Event, fix: Event) -> list[Event]:
    """The events that can be wrong answers to a problem: told in their own turn, said differently from the fix, and
    never the problem or any event declared to mend it."""
    by_id = {e.id: e for e in story.events}
    mends = {by_id[r.b].id for r in story.relations if r.kind == "fix" and r.a == problem.id and r.b in by_id}
    return [
        e
        for e in _in_turn(story)
        if e.sentence not in (problem.sentence, fix.sentence)
        and e.id not in mends
        and _say(story, e)
        and _say(story, e) != _say(story, fix)
    ]


def _fixes(story: Story) -> list[tuple[Event, Event]]:
    """Each fix relation as (problem event, the later event that mends it), the two told in different sentences and
    with another event to be a wrong answer (the same test the builder makes, so the tag and the item agree)."""
    by_id = {e.id: e for e in story.events}
    index = {s.id: i for i, s in enumerate(story.sentences)}
    out: list[tuple[Event, Event]] = []
    for r in story.relations:
        a, b = by_id.get(r.a), by_id.get(r.b)
        if (
            r.kind == "fix"
            and a
            and b
            and index.get(a.sentence, 0) < index.get(b.sentence, 0)
            and _fix_others(story, a, b)
        ):
            out.append((a, b))
    return out


def problem_fix_item(story: Story, *, seed: int = 0) -> Item:
    """Problem and fix: the problem event is said, and the cards are the event that mended it and up to two others the
    story tells (never the problem or another remedy for it); the key is the fix. At least two cards."""
    pairs = _fixes(story)
    if not pairs:
        raise CannotBuild(
            "needs a fix relation between two of its events, the problem told first, and another event to be wrong"
        )
    problem, fix = pairs[seed % len(pairs)]
    others = _fix_others(story, problem, fix)
    cards = _shuffled([_card(story, fix), *(_card(story, e) for e in others[:2])], seed)
    return Item(
        "problem_fix",
        f"{_say(story, problem)}. What did they do about it?",
        tuple(cards),
        (fix.id,),
        _ev([problem, fix]),
    )


def _changes(story: Story) -> list[tuple[Relation, tuple[str, str]]]:
    """Each change relation with its two words, kept only when both are in the story's own text."""
    text = " ".join(s.text for s in story.sentences)
    out: list[tuple[Relation, tuple[str, str]]] = []
    for r in story.relations:
        words = change_words(r.detail) if r.kind == "change" else None
        if (
            words
            and all(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I) for w in words)
            and _entity(story, r.a)
            and any(e.id == r.b for e in story.events)
        ):
            out.append((r, words))
    return out


def change_item(story: Story, *, seed: int = 0) -> Item:
    """Then and now: how a thing was is said and the cards are how it came to be, with how it was and the other
    changes' words as the wrong answers; the key is the new word."""
    changes = _changes(story)
    if not changes:
        raise CannotBuild("needs a change relation from one of its entities to an event, as 'before>after'")
    r, (before, after) = changes[seed % len(changes)]
    ev = next(e for e in story.events if e.id == r.b)
    pool = [
        w for other, ws in changes if other.id != r.id for w in ws if w.lower() not in (before.lower(), after.lower())
    ]
    words = list(dict.fromkeys([after, before, *pool]))[:3]
    thing = _entity(story, r.a)
    name = f"{thing.article} {thing.name}".strip() if thing else ""  # "the barn"
    cards = tuple(Card(w, w) for w in _shuffled(words, seed))
    return Item("change", f"Then {name} was {before}. What is it now?", cards, (after,), _ev([ev]))


def gap_item(story: Story, *, seed: int = 0) -> Item:
    """Fill the gap: a sentence with the word a wrong answer changes taken out (said as `BLANK`); the key is that
    word among the wrong answers' words for the same place."""
    options = _swaps(story)
    if not options:
        raise CannotBuild("needs a fact with a wrong answer one or two words from it, in its evidence sentence")
    pick = random.Random(seed).choice(options)  # noqa: S311 - a seeded pick of a sentence, not a secret
    text = next(s.text for s in story.sentences if s.id == pick.sentence)
    wrong = list(dict.fromkeys(o.wrong for o in options if o.fact == pick.fact and o.right == pick.right))
    cards = (Card("right", pick.right), *(Card(f"w{i}", w) for i, w in enumerate(wrong[:3])))
    prompt = f"Which word was missing? {_swap_word(text, pick.right, BLANK)}"
    return Item("gap", prompt, cards, ("right",), (pick.sentence,))


def fix_item(story: Story, *, seed: int = 0) -> Item:
    """Fix the story: the whole story as told with one sentence changed to a wrong answer's words (the prompt is that
    telling and the question); the key is the changed sentence among up to two true ones."""
    options = _swaps(story)
    if not options:
        raise CannotBuild("needs a fact with a wrong answer one or two words from it, in its evidence sentence")
    options = [o for o in options if _long_sentences(story, o.sentence)]
    if not options:
        raise CannotBuild("needs another sentence of three words to tap instead")
    rng = random.Random(seed)  # noqa: S311 - a seeded pick of a sentence, not a secret
    pick = rng.choice(options)
    others = _long_sentences(story, pick.sentence)
    told = " ".join(
        _swap_word(s.text, pick.right, pick.wrong) if s.id == pick.sentence else s.text for s in story.sentences
    )
    changed = next(_swap_word(s.text, pick.right, pick.wrong) for s in story.sentences if s.id == pick.sentence)
    rng.shuffle(others)
    cards = (Card("wrong", changed), *(Card(f"s{i}", s.text) for i, s in enumerate(others[:2])))
    return Item(
        "fix", f"{told} One sentence was changed. Which sentence is wrong?", cards, ("wrong",), (pick.sentence,)
    )


def clue_item(story: Story, *, seed: int = 0) -> Item:
    """Which sentence said it: a fact, and the sentence that states it among two others; the key is the fact's own."""
    facts = _clue_facts(story)
    if not facts:
        raise CannotBuild("needs a fact one sentence of three words states, and two other sentences")
    rng = random.Random(seed)  # noqa: S311 - a seeded pick of a fact, not a secret
    f = rng.choice(facts)
    others = _long_sentences(story, f.evidence[0])
    if len(others) < 2:
        raise CannotBuild("needs two other sentences of three words")
    rng.shuffle(others)
    right = next(s.text for s in story.sentences if s.id == f.evidence[0])
    cards = (Card("right", right), *(Card(f"s{i}", s.text) for i, s in enumerate(others[:2])))
    fact = f.text.rstrip(".!? ")
    return Item("clue", f"Which sentence said this: {fact}?", cards, ("right",), (f.evidence[0],))


def _ordinal_places(story: Story) -> list[int]:
    """The places (1 second, 2 third) a question can ask about: each event up to and including it is alone in its
    sentence, so its place in the telling is its place in `_in_turn`, and an event with another caption is there to
    be a wrong answer."""
    turns = _in_turn(story)
    per_sentence = Counter(e.sentence for e in story.events)
    out: list[int] = []
    for k in (1, 2):
        if len(turns) > k and all(per_sentence[e.sentence] == 1 for e in turns[: k + 1]):
            text = _say(story, turns[k])
            if any(_say(story, e) != text for e in turns if e.id != turns[k].id):
                out.append(k)
    return out


def ordinal_item(story: Story, *, seed: int = 0) -> Item:
    """What happened second or third (first is `first_item`): events in turn, the key the one at that place among up to
    three others."""
    evs = _in_turn(story)
    places = _ordinal_places(story) if len(evs) >= 4 else []
    if not places:
        raise CannotBuild("needs four events in different sentences, the first ones alone in theirs")
    rng = random.Random(seed)  # noqa: S311 - a seeded pick of a place, not a secret
    k = rng.choice(places)
    right = _card(story, evs[k])
    near = [_card(story, e) for e in evs if e.id != evs[k].id and _say(story, e) != right.text]
    rng.shuffle(near)
    return Item("ordinal", f"What happened {ORDINALS[k]}?", (right, *near[:3]), (evs[k].id,), _ev([evs[k]]))


def true_false_item(story: Story, *, fact: str | None = None, truth: bool = True) -> Item:
    """True or false: a fact as written, or with its `must_say` phrase swapped for the seed's first wrong answer."""
    options = _swappable(story)
    if not options:
        raise CannotBuild("needs a fact with a phrase to say and a wrong answer for it")
    chosen = next((o for o in options if o[0] == fact), None) if fact else options[0]
    if chosen is None:
        raise CannotBuild(f"fact {fact!r} has no phrase to swap or no wrong answer")
    fid, true, false = chosen
    ev = next(f.evidence for f in story.facts if f.id == fid)
    return Item("truefalse", true if truth else false, (Card("true", "True"), Card("false", "False")), truth, ev)


def _ev(events: Sequence[Event]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(e.sentence for e in events))


def _sentences_of(story: Story, entity_ids: Sequence[str]) -> tuple[str, ...]:
    ids = set(entity_ids)
    return _ev([e for e in story.events if {e.actor, e.object, e.place} & ids])


# ---- the matrix -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundType:
    """A round as data. `needs` are affordance tags (`affordances`); `levels` the story levels it is offered at (empty:
    all); `skills` what a correct answer credits; `derive` builds its item."""

    id: str
    family: str
    interaction: str
    needs: tuple[str, ...]
    derive: Callable[[Story], Item]
    levels: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()


ROUND_TYPES: tuple[RoundType, ...] = (
    RoundType("order", "sequence", "order-cards", ("sequence",), order_item, skills=("sequence",)),
    RoundType("first", "sequence", "pick-one", ("event-pair",), first_item, skills=("sequence",)),
    RoundType("scene", "place", "drag-to-target", ("positions",), scene_item, skills=("position",)),
    RoundType("route", "place", "order-cards", ("route",), route_item, skills=("sequence", "place")),
    RoundType("count", "maths", "pick-one", ("counts",), count_item, skills=("number",)),
    RoundType("sum", "maths", "pick-one", ("sums",), sum_item, skills=("number", "add")),
    RoundType("compare", "maths", "pick-one", ("compare",), compare_item, skills=("number", "compare")),
    RoundType("difference", "maths", "pick-one", ("differences",), difference_item, skills=("number", "subtract")),
    RoundType("who", "detail", "pick-one", ("actors",), who_item, skills=("detail",)),
    RoundType("cause", "cause", "match-pairs", ("causes",), cause_item, skills=("cause",)),
    RoundType("truefalse", "detail", "pick-one", ("swappable",), true_false_item, skills=("detail",)),
    RoundType("problem_fix", "cause", "pick-one", ("fixes",), problem_fix_item, skills=("cause",)),
    RoundType("change", "cause", "pick-one", ("changes",), change_item, skills=("cause",)),
    RoundType("gap", "words", "pick-one", ("swaps",), gap_item, skills=("detail",)),
    RoundType("fix", "detail", "pick-one", ("swaps", "spare-sentence"), fix_item, skills=("detail",)),
    RoundType("clue", "detail", "pick-one", ("clues",), clue_item, skills=("detail",)),
    RoundType("ordinal", "maths", "pick-one", ("ordinal",), ordinal_item, skills=("sequence", "number")),
)


def affordances(story: Story) -> frozenset[str]:
    """What the story offers, counted from its structure. The tags `RoundType.needs` name."""
    tags: set[str] = set()
    turns = _in_turn(story)
    if len(turns) >= 2:
        tags.add("event-pair")
    if len(turns) >= 3:
        tags.add("sequence")
    if len(_places(story)) >= 3:
        tags.add("route")
    if len(_positions(story)) >= 2:
        tags.add("positions")
    counts = _counts(story)
    if counts:
        tags.add("counts")
    if _sum_pair(story):
        tags.add("sums")
    if any(a.value != b.value and a.entity != b.entity for i, a in enumerate(counts) for b in counts[i + 1 :]):
        tags.add("compare")
    if _difference_pair(story):
        tags.add("differences")
    if _actors(story) and len([e for e in story.entities if e.kind == "character"]) >= 2:
        tags.add("actors")
    if len(_causes(story)) >= 2:
        tags.add("causes")
    if _fixes(story):
        tags.add("fixes")
    if _changes(story):
        tags.add("changes")
    if _swappable(story):
        tags.add("swappable")
    swaps = _swaps(story)
    if swaps:
        tags.add("swaps")
        if any(_long_sentences(story, w.sentence) for w in swaps):
            tags.add("spare-sentence")
    if any(len(_long_sentences(story, f.evidence[0])) >= 2 for f in _clue_facts(story)):
        tags.add("clues")
    if len(turns) >= 4 and _ordinal_places(story):
        tags.add("ordinal")
    return frozenset(tags)


@dataclass(frozen=True)
class Cell:
    """One round type for one story: `ok` when it can be built, else `reason`; `offered` when the story's level is one
    the round is offered at; `skills` what it credits."""

    round: str
    ok: bool
    offered: bool
    reason: str = ""
    skills: tuple[str, ...] = field(default=())


def matrix(story: Story, rounds: Sequence[RoundType] = ROUND_TYPES) -> tuple[Cell, ...]:
    """Every round type for `story`: built (not just tagged), so a cell is ok only when its item exists."""
    out: list[Cell] = []
    for r in rounds:
        offered = not r.levels or story.level in r.levels
        try:
            r.derive(story)
        except CannotBuild as e:
            out.append(Cell(r.id, False, offered, str(e), r.skills))
        else:
            out.append(Cell(r.id, True, offered, "", r.skills))
    return tuple(out)


def derive_all(story: Story, rounds: Sequence[RoundType] = ROUND_TYPES) -> dict[str, Item]:
    """The item of every round the story can feed."""
    out: dict[str, Item] = {}
    for r in rounds:
        try:
            out[r.id] = r.derive(story)
        except CannotBuild:
            continue
    return out


def check_matrix(story: Story, claimed: Collection[str] = (), rounds: Sequence[RoundType] = ROUND_TYPES) -> list[str]:
    """Problems: a claimed round that cannot build (with why), an unknown claim, and any round whose tags and
    derivation disagree (the tags say it can be built and it cannot, or the reverse). Empty when all is well."""
    by_id = {r.id: r for r in rounds}
    cells = {c.round: c for c in matrix(story, rounds)}
    tags = affordances(story)
    out: list[str] = []
    for c in claimed:
        if c not in by_id:
            out.append(f"{c}: no such round type")
        elif not cells[c].ok:
            out.append(f"{c}: claimed but cannot build: {cells[c].reason}")
    for r in rounds:
        tagged = all(n in tags for n in r.needs)
        if tagged != cells[r.id].ok:
            word = "says it can be built and it cannot" if tagged else "says it cannot be built and it can"
            out.append(f"{r.id}: its tags {word} ({cells[r.id].reason or 'it built'})")
    return out


# ---- coverage: is every fact tested twice, once on something the text did not show it as -----------------------------

# Rounds that ask a fact in a form the text did not use: a statement that may be false, a sentence with its word taken
# out, a sentence to mend, a clue to find the sentence by. A story's own questions and rounds about events (order, who,
# counts) ask what was heard, so they do not count as held out: a fact tested only that way is a fact the learner could
# pass by remembering the wording.
HELD_OUT = frozenset({"truefalse", "gap", "fix", "clue"})


@dataclass(frozen=True)
class FactCover:
    """How one fact is tested: `rounds` every way (the story's own questions as `question:<kind>`, then derived round
    ids), `held_out` the ones in `HELD_OUT`, and `problem` when there are fewer than two ways or none held out."""

    fact: str
    rounds: tuple[str, ...]
    held_out: tuple[str, ...]
    problem: str = ""


def coverage(story: Story) -> tuple[FactCover, ...]:
    """For every fact of the story, the ways it is tested and whether that is enough (at least two, one held out).

    A round tests a fact when it asks that fact (`truefalse`, `gap`, `fix`, `clue` name the fact they ask) or when its
    evidence sentences include one of the fact's (the story's own questions, and the rounds about events and counts).
    Reported, never enforced: a fact with a problem is a finding for the author to fix or to accept, as an untested
    claim is in a lesson."""
    derived = derive_all(story)
    named: dict[str, set[str]] = {}
    for fid, _true, _false in _swappable(story):
        named.setdefault(fid, set()).add("truefalse")
    for w in _swaps(story):
        named.setdefault(w.fact, set()).add("gap")
        if _long_sentences(story, w.sentence):
            named.setdefault(w.fact, set()).add("fix")
    for f in _clue_facts(story):
        if len(_long_sentences(story, f.evidence[0])) >= 2:
            named.setdefault(f.id, set()).add("clue")
    out: list[FactCover] = []
    for f in story.facts:
        ev = set(f.evidence)
        ways = set(named.get(f.id, ()))
        # a gap question is the same cloze as the derived `gap` round, so it counts as held out
        ways |= {
            q.kind if q.kind in HELD_OUT else f"question:{q.kind}" for q in story.questions if ev & set(q.evidence)
        }
        ways |= {r for r, item in derived.items() if r not in HELD_OUT and ev & set(item.evidence)}
        rounds = tuple(sorted(ways))
        held = tuple(r for r in rounds if r in HELD_OUT)
        problem = ""
        if len(rounds) < 2:
            problem = "tested by fewer than two round types"
        elif not held:
            problem = "no held-out round asks it in a form the text did not use"
        out.append(FactCover(f.id, rounds, held, problem))
    return tuple(out)
