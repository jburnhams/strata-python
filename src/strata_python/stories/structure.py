"""A story's structure: what the `describe-story` role reads out of a finished story (entities, events, facts, counts,
cause links, wrong answers for gap items) and the code checks that hold the reading to the text.

The program owns the text and its numbering (`structure_sentences`: `s1`, `s2`, ... across the whole story, the same
sentence split the judge sees), the model only describes it, in the shape of `strata_python.stories.model`, so every check is of
the description against the text, never of the text itself. A reading is plain JSON (what the model answered); the
checks and `structure_supports` read it as such, and `structure_story` puts it with the text into a `model.Story`, which
`stories.rounds` derives round items from. The score (`structure_score`) is the share of checks passed: it measures
consistency with the text, not correctness, so a reading a person has not looked at is a draft.

The same checks lived in strata-models' eval code (its `stories.structure_checks`) while the role was being chosen; this is
the copy apps use.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

from strata_python.stories.checks import sentences
from strata_python.stories.model import Story, StoryError, change_words, pack_from_dict, validate

Json = dict[str, Any]

_NUMBER_WORDS = {
    w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])
}
_CAUSE_WORDS = re.compile(r"\b(because|so|that is why|that's why)\b", re.I)
_PRONOUNS = re.compile(r"\b(he|she|it|they|him|her|them|his|its|their)\b", re.I)

# The round kinds a reading alone decides (the others need questions or word timings).
STRUCTURE_ROUNDS = ("order", "scene", "feelings", "cause", "maths", "retell")


def _s(x: Any) -> str | None:
    """x if it is a string, else None: a reading's ids and references are used as dict keys and in membership tests, and a
    model can return a list or an object where an id belongs."""
    return x if isinstance(x, str) else None


def _has_word(text: str, word: str) -> bool:
    return bool(word) and re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) is not None


def structure_sentences(story: Mapping[str, Any]) -> list[dict[str, str]]:
    """The story's sentences as the reading asks for them, `{"id": "s1", "text": ...}`, numbered across the whole story.
    `story` is the plain story the store keeps (`paragraphs`)."""
    return [{"id": f"s{i + 1}", "text": t} for i, t in enumerate(sentences(story.get("paragraphs", [])))]


def describe_context(story: Mapping[str, Any]) -> Json:
    """What the `describe-story` role is sent: the title and the numbered sentences. Never the questions or their keys."""
    return {"title": str(story.get("title", "")), "sentences": structure_sentences(story)}


def _entity_said(line: str, e: Mapping[str, Any]) -> bool:
    return _has_word(line, str(e.get("name", ""))) or _has_word(line, str(e.get("plural") or ""))


def _rows(st: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    raw = st.get(key, [])
    return [x for x in cast("list[Any]", raw) if isinstance(x, Mapping)] if isinstance(raw, list) else []


def structure_checks(
    story: Mapping[str, Any], structure: Mapping[str, Any] | None
) -> tuple[list[tuple[str, bool]], list[str]]:
    """What a reading of a story's structure gets right, as (check, passed) pairs, and the problems found: at least one
    entity and one event; every entity named in the story; every reference an event, quantity or relation makes declared
    (and, for an event's actor and object, said in its sentence or covered by a pronoun); events in story order; a stated
    number equal to the number said there; a fact's evidence sentences and must-say words in the story; a cause link only
    forward, and only where the later sentence says "because" or "so"; fix (a problem event to the later one that mends it), change (an entity to the event that changes it, "before>after" in detail), feeling, position and contains links between
    things that exist, with a feeling or position word that is in the story; wrong answers that are two different
    answers and not the fact itself."""
    sents = structure_sentences(story)
    text = {s["id"]: s["text"] for s in sents}
    order = {s["id"]: i for i, s in enumerate(sents)}
    body = " ".join(text.values())
    st: Mapping[str, Any] = structure if isinstance(structure, Mapping) else {}

    ents = {i: e for e in _rows(st, "entities") if (i := _s(e.get("id"))) is not None}
    events = {i: e for e in _rows(st, "events") if (i := _s(e.get("id"))) is not None}
    facts = {i: f for f in _rows(st, "facts") if (i := _s(f.get("id"))) is not None}
    checks: list[tuple[str, bool]] = []
    problems: list[str] = []

    def check(ok: bool, why: str) -> None:
        checks.append((why.split(":")[0], ok))
        if not ok:
            problems.append(why)

    check(bool(ents), "entities: the reading names no entity")
    check(bool(events), "events: the reading says no event")
    for e in ents.values():
        check(_entity_said(body, e), f"entity: {e.get('name')!r} is not in the story")
    last = -1
    for ev in events.values():
        sid = _s(ev.get("sentence"))
        check(sid in text, f"event: {ev.get('id')!r} is in no sentence {sid!r}")
        if sid is None or sid not in text:
            continue
        check(order[sid] >= last, f"order: event {ev.get('id')!r} goes back in the story")
        last = max(last, order[sid])
        for role in ("actor", "object", "place"):
            if ev.get(role) is None:
                continue
            ref = _s(ev.get(role))
            check(ref in ents, f"reference: event {ev.get('id')!r} {role} {ref!r} is not an entity")
            if ref is not None and ref in ents and role != "place":
                check(
                    _entity_said(text[sid], ents[ref]) or _PRONOUNS.search(text[sid]) is not None,
                    f"grounded: sentence {sid} does not say {ref!r}",
                )
    for f in facts.values():
        evidence = f.get("evidence", [])
        for sid in (_s(x) for x in (cast("list[Any]", evidence) if isinstance(evidence, list) else [])):
            check(sid in text, f"fact: {f.get('id')!r} evidence {sid!r} is no sentence")
        must = f.get("must_say")
        for w in cast("list[Any]", must) if isinstance(must, list) else []:
            check(_has_word(body, str(w)), f"fact: must-say {w!r} is not in the story")
    for q in _rows(st, "quantities"):
        sid = _s(q.get("sentence"))
        check(_s(q.get("entity")) in ents, f"reference: quantity {q.get('id')!r} entity is not an entity")
        if q.get("of") is not None:
            check(_s(q.get("of")) in ents, f"reference: quantity {q.get('id')!r} of {q.get('of')!r} is not an entity")
        if sid is None:
            continue
        check(sid in text, f"count: quantity {q.get('id')!r} is in no sentence {sid!r}")
        if sid in text:
            v = q.get("value")
            # Numbers are compared as numbers: "2" in the text is the value 2 and 2.0 alike.
            digits = [float(d) for d in re.findall(r"\d+(?:\.\d+)?", text[sid])]
            said = (isinstance(v, int | float) and not isinstance(v, bool) and float(v) in digits) or any(
                _NUMBER_WORDS.get(w) == v for w in re.findall(r"[a-z]+", text[sid].lower())
            )
            check(said, f"count: sentence {sid} does not say the number {v}")
    for r in _rows(st, "relations"):
        a, b, kind, detail = _s(r.get("a")), _s(r.get("b")), r.get("kind"), r.get("detail")
        if kind == "cause":
            ok = a in events and b in events
            check(ok, f"cause: relation {r.get('id')!r} links things that are not events")
            if ok and a is not None and b is not None:
                sa, sb = _s(events[a].get("sentence")), _s(events[b].get("sentence"))
                check(
                    sa in order and sb in order and order[sa] < order[sb] and _CAUSE_WORDS.search(text[sb]) is not None,
                    f"cause: {a!r} is given as the reason for {b!r}, which is not a later sentence saying 'because' or 'so'",
                )
        elif kind == "feeling":
            check(a in ents and b in events, f"feeling: relation {r.get('id')!r} needs an entity and an event")
            check(_has_word(body, str(detail or "")), f"feeling: {detail!r} is not a word of the story")
        elif kind == "fix":
            ok = a in events and b in events and a != b
            check(ok, f"fix: relation {r.get('id')!r} links things that are not two different events")
            if ok and a is not None and b is not None:
                sa, sb = _s(events[a].get("sentence")), _s(events[b].get("sentence"))
                check(
                    sa in order and sb in order and order[sa] < order[sb],
                    f"fix: {b!r} is given as the fix for {a!r}, which is not an earlier event",
                )
        elif kind == "change":
            words = change_words(str(detail) if detail is not None else None)
            check(a in ents and b in events, f"change: relation {r.get('id')!r} needs an entity and an event")
            check(words is not None, f"change: {detail!r} is not 'before>after', two different words")
            check(
                words is not None and all(_has_word(body, w) for w in words),
                f"change: {detail!r} is not two words of the story",
            )
        else:  # position, contains
            check(a in ents and b in ents, f"{kind}: relation {r.get('id')!r} links things that are not entities")
            if kind == "position":
                check(_has_word(body, str(detail or "")), f"position: {detail!r} is not a word of the story")
    for sd in _rows(st, "seeds"):
        raw = sd.get("wrong")
        wrong = [str(w).strip().lower() for w in (cast("list[Any]", raw) if isinstance(raw, list) else [])]
        fact = facts.get(_s(sd.get("fact")) or "")
        check(fact is not None, f"seed: no fact {sd.get('fact')!r}")
        # A wrong answer must not be the fact, nor one of the phrases a retelling has to say (that would be right too).
        right: set[str] = set()
        if fact is not None:
            right.add(str(fact.get("text", "")).strip().lower())
            must = fact.get("must_say")
            right.update(str(w).strip().lower() for w in (cast("list[Any]", must) if isinstance(must, list) else []))
        check(
            len(set(wrong)) >= 2 and not right & set(wrong),
            f"seed: the wrong answers for {sd.get('fact')!r} are not two different answers that differ from the fact",
        )
    return checks, problems


def structure_score(story: Mapping[str, Any], structure: Mapping[str, Any] | None) -> float:
    """The share of `structure_checks` passed, 0..1; 0 when there is no reading to check."""
    checks, _ = structure_checks(story, structure)
    return sum(ok for _, ok in checks) / len(checks) if checks and structure else 0.0


def structure_supports(structure: Mapping[str, Any] | None) -> dict[str, bool]:
    """Which round kinds a reading can feed, by the rules of `model.supports` for the kinds a reading alone decides:
    order needs events in three different sentences; scene a position (with its preposition) or contains link between two
    entities; feelings a feeling link (with its word) from an entity to an event; cause a cause link between two events;
    maths a quantity of an entity; retell a fact with must-say words."""
    st: Mapping[str, Any] = structure if isinstance(structure, Mapping) else {}
    ents = {_s(e.get("id")) for e in _rows(st, "entities")} - {None}
    events = {_s(e.get("id")) for e in _rows(st, "events")} - {None}
    rel = _rows(st, "relations")
    return {
        "order": len({_s(e.get("sentence")) for e in _rows(st, "events")} - {None}) >= 3,
        "scene": any(
            r.get("kind") in ("position", "contains")
            and _s(r.get("a")) in ents
            and _s(r.get("b")) in ents
            and (r.get("kind") == "contains" or bool(r.get("detail")))
            for r in rel
        ),
        "feelings": any(
            r.get("kind") == "feeling" and _s(r.get("a")) in ents and _s(r.get("b")) in events and bool(r.get("detail"))
            for r in rel
        ),
        "cause": any(r.get("kind") == "cause" and _s(r.get("a")) in events and _s(r.get("b")) in events for r in rel),
        "maths": any(_s(q.get("entity")) in ents for q in _rows(st, "quantities")),
        "retell": any(isinstance(f.get("must_say"), list) and bool(f["must_say"]) for f in _rows(st, "facts")),
    }


def structure_story(story: Mapping[str, Any], structure: Mapping[str, Any], *, id: str, level: str = "") -> Story:
    """The reading with the text as a `model.Story` (sentences `s1`... in paragraphs `p1`...), for `stories.rounds` to derive
    round items from. `StoryError` names the first thing that does not fit the model (a reading that fails
    `structure_checks` can still load; one that cannot be loaded is no use to a round)."""
    seen: list[dict[str, str]] = []
    n = 0
    for pi, para in enumerate(story.get("paragraphs", []), start=1):
        for text in sentences([para]):
            n += 1
            seen.append({"id": f"s{n}", "text": text, "paragraph": f"p{pi}"})
    body: Json = {
        "id": id,
        "title": str(story.get("title", "")),
        "level": level or "unset",
        "sentences": seen,
    }
    for key in ("entities", "events", "facts", "quantities", "relations", "seeds", "hooks"):
        if key in structure:
            body[key] = structure[key]
    try:
        out = pack_from_dict({"stories": [body]}).stories[0]
    except (TypeError, KeyError, AttributeError) as e:  # a reading of the wrong shape (a string where a list belongs)
        raise StoryError(f"the reading does not fit the story model: {e}") from e
    return validate(out)
