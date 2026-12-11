"""The story model: sentences, facts, entities, events, quantities, relations, hooks, questions and the pack file.

A story is plain data that code and models both read: the text is cut into sentences with ids, and everything a round
needs (a fact to ask about, an event to put in order, a character to draw, a count to add up) points back at those
sentence and entity ids. Rounds are then derived by code from the model (ordering, scene and route rounds come from
the events), never written by hand, so a story cannot disagree with its own questions. Standard library only.

    pack = load_pack("stories.json")           # .json or .toml, checked on load: StoryError names the first problem
    story = pack.stories[0]
    support(story)                             # which round types this story can feed
    dump_pack(pack, "stories.json")            # round-trips; fields equal to their default are left out
    json_schema()                              # the pack file as a JSON Schema, for editors and for models

Why it is shaped this way:

- **Frozen dataclasses and tuples.** A story is a value: a loop that edits it makes a new one (`dataclasses.replace`),
  so the history of candidates is a list of values and nothing is changed behind its back.
- **One codec for load, dump and schema**, driven by the type hints, so a new field is one line and the three cannot
  drift apart. Unknown keys are refused: a typo in a pack must not become a silently missing fact.
- **Validation at load, not on construction**, so a loop can build a half-finished candidate and `problems(story)` lists
  everything wrong with it at once, while `load_pack` refuses a pack with any problem.
- **Levels are names** (`"early"`, `"year2"`), never ages; limits for a level are data in the checks, not here.
- **No personal data**: names here are characters in the story, never a learner. Slots (`{hero}`) let a story be
  re-skinned with other picture-backed entities later; the fields are here now so packs written today keep working.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import tomllib
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, get_args, get_origin, get_type_hints

__all__ = [
    "PACK_VERSION",
    "ROUND_KINDS",
    "Choice",
    "Entity",
    "Event",
    "Fact",
    "Hook",
    "Pack",
    "Quantity",
    "Question",
    "Relation",
    "Seed",
    "Sentence",
    "Story",
    "StoryError",
    "Support",
    "WordTiming",
    "dump_pack",
    "json_schema",
    "load_pack",
    "pack_from_dict",
    "pack_to_dict",
    "problems",
    "support",
    "supports",
    "validate",
]

Status = Literal["draft", "reviewed", "approved"]
EntityKind = Literal["character", "object", "place"]
FactKind = Literal["who", "what", "where", "colour", "count", "order", "cause", "feeling", "word"]
QuantityKind = Literal["count", "comparison", "share"]
RelationKind = Literal["cause", "feeling", "position", "contains"]
QuestionKind = Literal["detail", "gap", "order", "sequence"]


class StoryError(ValueError):
    """A pack or story that does not fit the model; the message says where (`stories[0].facts[2].evidence[0]`)."""


@dataclass(frozen=True)
class WordTiming:
    """One spoken word: its text and where it starts and ends in the sentence's clip, in seconds."""

    word: str
    start: float
    end: float


@dataclass(frozen=True)
class Sentence:
    """One sentence of the text. `paragraph` groups sentences; `clips` and `words` are filled in by the build step
    (`stories.build`): the served names of the clips that say it, in order (usually one, two where a line ends in a
    word of its own), and each word's time on the timeline of those clips played end to end."""

    id: str
    text: str
    paragraph: str = "p1"
    words: tuple[WordTiming, ...] = ()
    clips: tuple[str, ...] = ()


@dataclass(frozen=True)
class Entity:
    """A character, object or place, with what a picture and a spoken name need. `slot` names a re-skinnable role."""

    id: str
    kind: EntityKind
    name: str
    plural: str | None = None
    article: str = "the"
    picture: str | None = None
    tags: tuple[str, ...] = ()
    spoken: str | None = None
    slot: str | None = None


@dataclass(frozen=True)
class Fact:
    """Something a reader should take from the story. `must_say` are phrases a retelling has to contain."""

    id: str
    kind: FactKind
    text: str
    must_say: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    picture: str | None = None


@dataclass(frozen=True)
class Event:
    """One thing that happens, in story order, as entity ids; `caption` is the short words on a picture card."""

    id: str
    action: str
    sentence: str
    actor: str | None = None
    object: str | None = None
    place: str | None = None
    caption: str | None = None


@dataclass(frozen=True)
class Quantity:
    """A number in the story for a maths round: how many of `entity`, compared with or shared among `of`."""

    id: str
    kind: QuantityKind
    entity: str
    value: float
    of: str | None = None
    sentence: str | None = None


@dataclass(frozen=True)
class Relation:
    """A link between two things: `cause` (event to event), `feeling` (entity at event, `detail` the feeling word),
    `position` and `contains` (entity to entity, `detail` the preposition for position)."""

    id: str
    kind: RelationKind
    a: str
    b: str
    detail: str | None = None


@dataclass(frozen=True)
class Hook:
    """A subject hook: the story is a way into this subject and credits these skills."""

    id: str
    subject: str
    skills: tuple[str, ...] = ()


@dataclass(frozen=True)
class Seed:
    """Wrong answers for a fact, matched in grammar; `sounds_checked` says none sounds like the right answer."""

    fact: str
    wrong: tuple[str, ...]
    sounds_checked: bool = False


@dataclass(frozen=True)
class Choice:
    """One answer to pick from."""

    id: str
    text: str


@dataclass(frozen=True)
class Question:
    """A question with its choices. `key` is choice ids: one for a detail or gap, the whole order for a sequence."""

    id: str
    kind: QuestionKind
    skill: str
    prompt: str
    choices: tuple[Choice, ...]
    key: tuple[str, ...]
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Story:
    """A short story and what its rounds need. Only `id`, `title`, `level` and `sentences` are required."""

    id: str
    title: str
    level: str
    sentences: tuple[Sentence, ...]
    status: Status = "draft"
    language: str = "en-GB"
    theme: str | None = None
    brief: str | None = None
    stops: tuple[str, ...] = ()
    facts: tuple[Fact, ...] = ()
    entities: tuple[Entity, ...] = ()
    events: tuple[Event, ...] = ()
    quantities: tuple[Quantity, ...] = ()
    relations: tuple[Relation, ...] = ()
    hooks: tuple[Hook, ...] = ()
    seeds: tuple[Seed, ...] = ()
    questions: tuple[Question, ...] = ()
    tags: tuple[str, ...] = ()


PACK_VERSION = 1  # the only file format so far; a newer pack is refused rather than half read


@dataclass(frozen=True)
class Pack:
    """A pack file: stories that go together. `version` is the file format's."""

    stories: tuple[Story, ...]
    version: int = PACK_VERSION


# --- the codec: one walk over the type hints serves load, dump and schema --------------------------------------------

_T = TypeVar("_T")


def _fail(path: str, message: str) -> StoryError:
    return StoryError(f"{path}: {message}")


def _is_union(tp: Any) -> bool:
    return get_origin(tp) in (types.UnionType, typing.Union)


def _decode(tp: Any, value: Any, path: str) -> Any:
    if _is_union(tp):
        if value is None and type(None) in get_args(tp):
            return None
        (inner,) = [a for a in get_args(tp) if a is not type(None)]
        return _decode(inner, value, path)
    if get_origin(tp) is Literal:
        if value not in get_args(tp):
            raise _fail(path, f"{value!r} is not one of {', '.join(map(repr, get_args(tp)))}")
        return value
    if get_origin(tp) is tuple:
        if not isinstance(value, list):
            raise _fail(path, "expected a list")
        (item,) = get_args(tp)[:1]
        return tuple(_decode(item, v, f"{path}[{i}]") for i, v in enumerate(cast("list[Any]", value)))
    if dataclasses.is_dataclass(tp):
        return _decode_dataclass(cast("type[Any]", tp), value, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise _fail(path, "expected true or false")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _fail(path, "expected a whole number")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _fail(path, "expected a number")
        try:
            number = float(value)
        except OverflowError:  # a whole number too big for a float
            raise _fail(path, "expected a finite number") from None
        if not math.isfinite(number):
            raise _fail(path, "expected a finite number")  # NaN would also make a JSON file other tools refuse
        return number
    if tp is str:
        if not isinstance(value, str):
            raise _fail(path, "expected text")
        return value
    raise TypeError(f"unsupported type {tp!r}")  # pragma: no cover  (a model bug, not bad input)


def _decode_dataclass(cls: type[_T], value: Any, path: str) -> _T:
    if not isinstance(value, Mapping):
        raise _fail(path, "expected an object")
    data = cast("Mapping[str, Any]", value)
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cast("Any", cls))}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise _fail(path, f"unknown field {unknown[0]!r} (known: {', '.join(fields)})")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name in data:
            kwargs[name] = _decode(hints[name], data[name], f"{path}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise _fail(path, f"missing {name!r}")
    return cls(**kwargs)


def _encode(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(value):
            v = getattr(value, f.name)
            if f.default is not dataclasses.MISSING and v == f.default:
                continue  # left out when it is the default, so a pack file stays readable
            out[f.name] = _encode(v)
        return out
    if isinstance(value, tuple):
        return [_encode(v) for v in cast("tuple[Any, ...]", value)]
    return value


def _schema(tp: Any) -> dict[str, Any]:
    if _is_union(tp):
        inner = [a for a in get_args(tp) if a is not type(None)]
        return {"anyOf": [*(_schema(a) for a in inner), {"type": "null"}]}
    if get_origin(tp) is Literal:
        return {"enum": list(get_args(tp))}
    if get_origin(tp) is tuple:
        return {"type": "array", "items": _schema(get_args(tp)[0])}
    if dataclasses.is_dataclass(tp):
        hints = get_type_hints(tp)
        props: dict[str, Any] = {}
        required: list[str] = []
        for f in dataclasses.fields(tp):
            props[f.name] = _schema(hints[f.name])
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                required.append(f.name)
        doc = (tp.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
        return {"type": "object", "description": doc, "properties": props, "required": required,
                "additionalProperties": False}  # fmt: skip
    return {"type": {str: "string", int: "integer", float: "number", bool: "boolean"}[tp]}


def json_schema() -> dict[str, Any]:
    """The pack file as a JSON Schema (draft 2020-12), written from the same type hints the loader reads."""
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Story pack",
        **_schema(Pack),
    }
    schema["properties"]["version"] = {"const": PACK_VERSION}  # what `pack_from_dict` accepts, so an editor agrees
    return schema


# --- validation -------------------------------------------------------------------------------------------------------

_SLOT = re.compile(r"\{(\w+)\}")


def _dupes(ids: list[str]) -> list[str]:
    return sorted({i for i in ids if ids.count(i) > 1})


def problems(story: Story) -> list[str]:
    """Everything wrong with a story, each as a sentence naming where; empty when it is sound.

    A field of the wrong type or a kind outside its list is reported alone (the rest reads those fields, so it could
    not be trusted); fix it and the structural problems follow.
    """
    out: list[str] = []
    try:  # what `dump_pack` would refuse (a kind not in its list, NaN, a wrong type), so `validate` and the file agree
        _decode(Story, _encode(story), "story")
    except StoryError as e:
        return [str(e)]  # the rest reads the story's fields, which a wrong type could make crash rather than report
    sentence_ids = {s.id for s in story.sentences}
    entity_ids = {e.id for e in story.entities}
    event_ids = {e.id for e in story.events}
    slots = {e.slot for e in story.entities if e.slot}

    def unique(label: str, ids: list[str]) -> None:
        out.extend(f"{label} id {d!r} is used more than once" for d in _dupes(ids))

    def sentence(where: str, ref: str | None) -> None:
        if ref is not None and ref not in sentence_ids:
            out.append(f"{where}: no sentence {ref!r}")

    def entity(where: str, ref: str | None) -> None:
        if ref is not None and ref not in entity_ids:
            out.append(f"{where}: no entity {ref!r}")

    if not story.sentences:
        out.append("a story needs at least one sentence")
    unique("sentence", [s.id for s in story.sentences])
    unique("entity", [e.id for e in story.entities])
    unique("fact", [f.id for f in story.facts])
    unique("event", [e.id for e in story.events])
    unique("quantity", [q.id for q in story.quantities])
    unique("relation", [r.id for r in story.relations])
    unique("hook", [h.id for h in story.hooks])
    unique("question", [q.id for q in story.questions])

    for s in story.sentences:
        prev = 0.0  # times run from the start of the sentence's clip, so none is before it
        for w in s.words:
            if w.start < prev or w.end < w.start:
                out.append(f"sentence {s.id!r}: word {w.word!r} has times out of order")
                break
            prev = w.end
    for ref in story.stops:
        sentence("stops", ref)
    for f in story.facts:
        for ref in f.evidence:
            sentence(f"fact {f.id!r} evidence", ref)
    for e in story.events:
        sentence(f"event {e.id!r}", e.sentence)
        for role, ref in (("actor", e.actor), ("object", e.object), ("place", e.place)):
            entity(f"event {e.id!r} {role}", ref)
    for q in story.quantities:
        entity(f"quantity {q.id!r}", q.entity)
        entity(f"quantity {q.id!r} of", q.of)
        if q.kind != "count" and q.of is None:
            out.append(f"quantity {q.id!r}: a {q.kind} needs `of`, the thing it is set against")
        sentence(f"quantity {q.id!r}", q.sentence)
    for r in story.relations:
        if r.kind == "cause":
            for end, ref in (("a", r.a), ("b", r.b)):
                if ref not in event_ids:
                    out.append(f"relation {r.id!r} {end}: no event {ref!r}")
        elif r.kind == "feeling":
            entity(f"relation {r.id!r} a", r.a)
            if r.b not in event_ids:
                out.append(f"relation {r.id!r} b: no event {r.b!r}")
            if not r.detail:
                out.append(f"relation {r.id!r}: a feeling needs its word in detail")
        else:
            entity(f"relation {r.id!r} a", r.a)
            entity(f"relation {r.id!r} b", r.b)
            if r.kind == "position" and not r.detail:
                out.append(f"relation {r.id!r}: a position needs its preposition in detail")
    fact_ids = {f.id for f in story.facts}
    for sd in story.seeds:
        if sd.fact not in fact_ids:
            out.append(f"seed: no fact {sd.fact!r}")
    for q in story.questions:
        out.extend(_question_problems(q, sentence_ids))

    texts = [s.text for s in story.sentences] + [f.text for f in story.facts]
    texts += [e.caption for e in story.events if e.caption]
    texts += [q.prompt for q in story.questions] + [c.text for q in story.questions for c in q.choices]
    for text in texts:
        out.extend(
            f"slot {{{n}}} in {text!r} has no entity with that slot" for n in _SLOT.findall(text) if n not in slots
        )
    return out


def _question_problems(q: Question, sentence_ids: set[str]) -> list[str]:
    out: list[str] = []
    ids = [c.id for c in q.choices]
    if not ids:
        out.append(f"question {q.id!r}: a question needs choices")
    if _dupes(ids):
        out.append(f"question {q.id!r}: choice id {_dupes(ids)[0]!r} is used more than once")
    unknown = [k for k in q.key if k not in ids]
    if unknown:
        out.append(f"question {q.id!r}: key {unknown[0]!r} is not among the choices")
    elif q.kind == "sequence":
        if sorted(q.key) != sorted(ids):
            out.append(f"question {q.id!r}: a sequence key must order every card exactly once")
    elif len(q.key) != 1:
        out.append(f"question {q.id!r}: a {q.kind} question has exactly one key")
    out.extend(f"question {q.id!r} evidence: no sentence {ref!r}" for ref in q.evidence if ref not in sentence_ids)
    return out


def validate(story: Story) -> Story:
    """Return the story if it has no problems, else raise `StoryError` with the first (and a count of the rest)."""
    found = problems(story)
    if found:
        more = f" (and {len(found) - 1} more)" if len(found) > 1 else ""
        raise StoryError(f"story {story.id!r}: {found[0]}{more}")
    return story


ROUND_KINDS: tuple[str, ...] = (
    "detail",
    "gap",
    "order",
    "scene",
    "feelings",
    "cause",
    "maths",
    "retell",
    "timed",
    "reskin",
)


@dataclass(frozen=True)
class Support:
    """Whether a story can feed a round kind and, when it cannot, the one thing it lacks (a sentence a person can act on)."""

    ok: bool
    reason: str = ""


def supports(story: Story, round_kind: str) -> Support:
    """Can `story` feed `round_kind`? Decided from structure alone, with the first missing piece as the reason.

    A round is only offered when it can be made well: a gap round needs a gap question with the key and two wrong
    answers, an order round needs three or more distinct moments to put in sequence (events in different sentences, or
    an order question with three choices), a cause round needs a cause link between two events of the story, a maths
    round needs a quantity about an entity the story has."""
    if round_kind not in ROUND_KINDS:
        raise ValueError(f"unknown round kind {round_kind!r}; one of {', '.join(ROUND_KINDS)}")
    qs = story.questions
    event_ids = {e.id for e in story.events}
    entity_ids = {e.id for e in story.entities}

    def keyed(q: Question, minimum: int) -> bool:
        """Enough choices, and a key that names choices of the question (one for a detail or gap)."""
        ids = {c.id for c in q.choices}
        one = q.kind in ("detail", "gap")
        return len(q.choices) >= minimum and bool(q.key) and (len(q.key) == 1 or not one) and set(q.key) <= ids

    def lacks(missing: str) -> Support:
        return Support(False, missing)

    match round_kind:
        case "detail":
            if not any(q.kind == "detail" and keyed(q, 2) for q in qs):
                return lacks("needs a detail question with two or more choices and a key that is one of them")
        case "gap":
            if not any(q.kind == "gap" and keyed(q, 3) for q in qs):
                return lacks("needs a gap question with the right word, marked as the key, and two wrong ones")
        case "order":
            moments = len({e.sentence for e in story.events})
            if not (moments >= 3 or any(q.kind in ("order", "sequence") and keyed(q, 3) for q in qs)):
                return lacks(
                    "needs three or more events in different sentences, or an order question with three choices"
                )
        case "scene":
            if not any(
                r.kind in ("position", "contains")
                and r.a in entity_ids
                and r.b in entity_ids
                and (r.kind == "contains" or r.detail)
                for r in story.relations
            ):
                return lacks("needs a position (with its preposition) or contains relation between two of its entities")
        case "feelings":
            if not any(
                r.kind == "feeling" and r.a in entity_ids and r.b in event_ids and r.detail for r in story.relations
            ):
                return lacks(
                    "needs a feeling relation (with its feeling word) from one of its entities at one of its events"
                )
        case "cause":
            if not any(r.kind == "cause" and r.a in event_ids and r.b in event_ids for r in story.relations):
                return lacks("needs a cause relation between two of its events")
        case "maths":
            if not any(x.entity in entity_ids for x in story.quantities):
                return lacks("needs a quantity about one of its entities")
        case "retell":
            if not any(f.must_say for f in story.facts):
                return lacks("needs a fact with words a retelling must say")
        case "timed":
            if not (story.sentences and all(s.words for s in story.sentences)):
                return lacks("needs word timings on every sentence")
        case _:  # reskin
            if not any(e.slot for e in story.entities):
                return lacks("needs an entity with a slot to re-skin")
    return Support(True)


def support(story: Story) -> dict[str, bool]:
    """Which round kinds the story can feed: `supports` for every kind (the round-support row)."""
    return {k: supports(story, k).ok for k in ROUND_KINDS}


# --- pack files -------------------------------------------------------------------------------------------------------


def pack_from_dict(data: Mapping[str, Any]) -> Pack:
    """Build and check a pack from plain data (what JSON or TOML gave); `StoryError` names the first problem."""
    pack = _decode(Pack, data, "pack")
    if pack.version != PACK_VERSION:
        raise StoryError(f"pack.version: {pack.version} is not a version this code reads ({PACK_VERSION})")
    ids = [s.id for s in pack.stories]
    if _dupes(ids):
        raise StoryError(f"pack: story id {_dupes(ids)[0]!r} is used more than once")
    for story in pack.stories:
        validate(story)
    return pack


def pack_to_dict(pack: Pack) -> dict[str, Any]:
    """The pack as plain data, fields at their default left out; `pack_from_dict` reads it back."""
    return _encode(pack)


def load_pack(path: str | Path) -> Pack:
    """Read a `.json` or `.toml` pack file and check it."""
    p = Path(path)
    try:
        if p.suffix == ".toml":
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            raise StoryError(f"{p}: a pack is a .json or .toml file")
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as e:
        raise StoryError(f"{p}: not valid {p.suffix[1:].upper()}: {e}") from e
    return pack_from_dict(cast("Mapping[str, Any]", data))


def dump_pack(pack: Pack, path: str | Path) -> None:
    """Write the pack as JSON (checked first, so a file on disk always loads); a `.toml` path is refused."""
    if Path(path).suffix != ".json":
        raise StoryError(f"{path}: packs are written as .json (TOML can be read, not written)")
    pack_from_dict(pack_to_dict(pack))
    Path(path).write_text(json.dumps(pack_to_dict(pack), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
