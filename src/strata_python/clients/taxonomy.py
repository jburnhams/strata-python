"""Client for strata-taxonomy's everyday words: the word lists, the picture catalogue and what each item means.
Standard library only.

    from strata_python.clients import taxonomy

    pictures = taxonomy.word_list("pictures")          # whole, with a `version` to keep beside what was loaded
    pictures.version, pictures.items[0].label, pictures.meanings["oewn-02141851-n"].definition
    found = taxonomy.find("sheep")                     # what is there for this word?
    found.picture, found.meaning                       # the surest picture ("ewe", chosen for it) and its usual meaning
    taxonomy.meaning("oewn-02141851-n").above          # what a bat is a kind of

    wanted = taxonomy.word_list("key-concepts")        # what a library should be able to show
    taxonomy.missing(wanted.items, meanings=mine, names=my_names)   # the ones this app has nothing for

A list is meant to be loaded and kept, not read on every request: compare `lists()`'s versions with the one kept, and
load again when it moved. An app then goes on working while strata-taxonomy is down.

Two items are the same thing when their `meaning` is the same id (Open English WordNet) and their `relation` is `exact`;
`broad` says the item is only one kind of that meaning.

The service URL is `STRATA_TAXONOMY_URL` (default `http://127.0.0.1:8378`), read on each call. Errors are `Rejected`
(4xx: 404 for a list or meaning it does not have) and `Unavailable` (down or 5xx), re-exported from
`strata_python.client`. `raw` keeps each whole answer, so fields a newer server adds can be read before this client
knows them."""

from __future__ import annotations

import time
import urllib.parse
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, cast
from urllib.parse import urlencode

from strata_python.client import Json, Rejected, ServiceClient, Unavailable, env_url
from strata_python.clients import _taxonomy_types as _types

DEFAULT_URL = "http://127.0.0.1:8378"
ENV_URL = env_url("STRATA_TAXONOMY_URL", DEFAULT_URL)

__all__ = [
    "DEFAULT_URL",
    "ENV_URL",
    "TAXONOMY_SCHEMA_MODELS",
    "TAXONOMY_V1_ROUTES",
    "ColourEntry",
    "CategoryBook",
    "CategoryNode",
    "Colouring",
    "Concept",
    "ConceptBook",
    "ConceptName",
    "Ensured",
    "Found",
    "FoundPicture",
    "GameWorldSummary",
    "HolderStep",
    "ListItem",
    "ListSummary",
    "ListedWord",
    "Material",
    "Meaning",
    "MeaningDetail",
    "Named",
    "Near",
    "PartFact",
    "Place",
    "PlausibleMaterials",
    "Pronunciation",
    "PronunciationVariant",
    "Rejected",
    "Route",
    "RouteLeg",
    "TaxonomyClient",
    "ThingContents",
    "ThingRef",
    "Unavailable",
    "Understood",
    "Whereabouts",
    "WordLinks",
    "WordList",
    "WordListEntry",
    "WordPage",
    "WordPronunciation",
    "WordRecord",
    "WorldFacts",
    "WorldGap",
    "WorldGapsReport",
    "available",
    "find",
    "lists",
    "meaning",
    "missing",
    "name_table",
    "word_list",
]


def _empty_json() -> Json:
    return {}


def _opt(d: Json, key: str) -> str | None:
    v = d.get(key)
    return None if v is None else str(v)


def _rows(d: Json, key: str) -> list[Json]:
    return cast("list[Json]", d.get(key) or [])


def _strings(d: Json, key: str) -> tuple[str, ...]:
    return tuple(str(v) for v in cast("list[Any]", d.get(key) or []))


def _fields(d: Json) -> Mapping[str, str]:
    return {str(k): str(v) for k, v in cast("Json", d.get("fields") or {}).items()}


@dataclass(frozen=True)
class Meaning:
    """One meaning in WordNet's words. `use` is `main` or `also` where `find` answers for a word whose meanings a reader
    has settled, else None."""

    id: str
    part_of_speech: str
    words: tuple[str, ...]
    definition: str
    topic: str = ""
    kind_of: tuple[str, ...] = ()
    wikidata: str | None = None
    use: str | None = None
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> Meaning:
        return cls(
            id=str(d["id"]),
            part_of_speech=str(d["part_of_speech"]),
            words=_strings(d, "words"),
            definition=str(d["definition"]),
            topic=str(d.get("topic") or ""),
            kind_of=_strings(d, "kind_of"),
            wikidata=_opt(d, "wikidata"),
            use=_opt(d, "use"),
            raw=d,
        )


@dataclass(frozen=True)
class ListSummary:
    name: str
    domain: str
    items: int
    version: str
    raw: Json = field(default_factory=_empty_json, repr=False)
    path: str = ""

    @classmethod
    def from_json(cls, d: Json) -> ListSummary:
        return cls(
            name=str(d["name"]),
            domain=str(d["domain"]),
            items=int(d["items"]),
            version=str(d["version"]),
            path=str(d.get("path") or ""),
            raw=d,
        )


@dataclass(frozen=True)
class ListItem:
    """One row of a list. `names` are its other names by kind (`alias`, `plural`, and a picture's search `keyword`s,
    which do not name it); `fields` is the row as the list has it, blank cells left out."""

    id: str
    label: str
    status: str | None = None
    names: tuple[tuple[str, str], ...] = ()
    fields: Mapping[str, str] = field(default_factory=dict[str, str])
    meaning: str | None = None
    relation: str | None = None
    also: tuple[str, ...] = ()
    raw: Json = field(default_factory=_empty_json, repr=False)
    pronunciation: str | None = None

    def named(self, kind: str) -> tuple[str, ...]:
        return tuple(text for k, text in self.names if k == kind)

    @classmethod
    def from_json(cls, d: Json) -> ListItem:
        return cls(
            id=str(d["id"]),
            label=str(d["label"]),
            status=_opt(d, "status"),
            names=tuple((str(n["kind"]), str(n["text"])) for n in _rows(d, "names")),
            fields=_fields(d),
            meaning=_opt(d, "meaning"),
            relation=_opt(d, "relation"),
            also=_strings(d, "also"),
            pronunciation=_opt(d, "pronunciation"),
            raw=d,
        )


@dataclass(frozen=True)
class WordList:
    """A whole list, with every meaning its items name."""

    name: str
    version: str
    items: tuple[ListItem, ...]
    meanings: Mapping[str, Meaning]
    raw: Json = field(default_factory=_empty_json, repr=False)
    domain: str = ""
    path: str = ""

    @classmethod
    def from_json(cls, d: Json) -> WordList:
        meanings = cast("dict[str, Json]", d.get("meanings") or {})
        return cls(
            name=str(d["name"]),
            version=str(d["version"]),
            items=tuple(ListItem.from_json(i) for i in _rows(d, "items")),
            meanings={k: Meaning.from_json(m) for k, m in meanings.items()},
            domain=str(d.get("domain") or ""),
            path=str(d.get("path") or ""),
            raw=d,
        )


def missing(
    items: Iterable[ListItem], *, meanings: Collection[str], names: Mapping[str, str | None]
) -> tuple[ListItem, ...]:
    """The items an app has nothing for, in the list's order. `meanings` are the ids of what it can show; `names` are
    the names it answers to, in lower case, each with its meaning, or None where the app does not know it.

    Meaning decides wherever both sides know it, so a palm tree is not the palm of a hand. A name counts only when one
    side has no meaning to compare."""

    def held(i: ListItem) -> bool:
        if i.meaning and i.meaning in meanings:
            return True
        called = (n.lower() for n in (i.label, *i.named("alias"), *i.named("plural")))
        return any(n in names and not (i.meaning and names[n]) for n in called)

    return tuple(i for i in items if not held(i))


@dataclass(frozen=True)
class FoundPicture:
    """A picture by the name strata-etch knows it by. `by` says how it was found: `chosen` for this word, called the same
    `name`, or having the same `meaning`."""

    id: str
    name: str
    heading: str
    by: str
    relation: str | None = None
    variant_of: str | None = None
    variant: str | None = None
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> FoundPicture:
        return cls(
            id=str(d["id"]),
            name=str(d["name"]),
            heading=str(d["heading"]),
            by=str(d["by"]),
            relation=_opt(d, "relation"),
            variant_of=_opt(d, "variant_of"),
            variant=_opt(d, "variant"),
            raw=d,
        )


@dataclass(frozen=True)
class ListedWord:
    list: str
    id: str
    label: str
    fields: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True)
class Found:
    """What is held about one word, surest first in each part; every part is empty for a word nobody has."""

    name: str
    pictures: tuple[FoundPicture, ...] = ()
    words: tuple[ListedWord, ...] = ()
    meanings: tuple[Meaning, ...] = ()
    raw: Json = field(default_factory=_empty_json, repr=False)

    @property
    def picture(self) -> FoundPicture | None:
        return self.pictures[0] if self.pictures else None

    @property
    def meaning(self) -> Meaning | None:
        """The word's usual meaning, or its only one. None when it has several and nobody has settled which is usual:
        guessing would join two different things."""
        main = next((m for m in self.meanings if m.use == "main"), None)
        return main or (self.meanings[0] if len(self.meanings) == 1 else None)

    @classmethod
    def from_json(cls, d: Json) -> Found:
        return cls(
            name=str(d["name"]),
            pictures=tuple(FoundPicture.from_json(p) for p in _rows(d, "pictures")),
            words=tuple(
                ListedWord(list=str(w["list"]), id=str(w["id"]), label=str(w["label"]), fields=_fields(w))
                for w in _rows(d, "words")
            ),
            meanings=tuple(Meaning.from_json(m) for m in _rows(d, "meanings")),
            raw=d,
        )


@dataclass(frozen=True)
class MeaningDetail:
    """A meaning, what is `above` it (nearest first), its `kinds`, and the ids and labels of what has it."""

    meaning: Meaning
    above: tuple[Meaning, ...] = ()
    kinds: tuple[Meaning, ...] = ()
    words: tuple[tuple[str, str], ...] = ()
    pictures: tuple[tuple[str, str], ...] = ()
    places: tuple[tuple[str, str], ...] = ()
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> MeaningDetail:
        def held(key: str) -> tuple[tuple[str, str], ...]:
            return tuple((str(x["id"]), str(x["label"])) for x in _rows(d, key))

        return cls(
            meaning=Meaning.from_json(d),
            above=tuple(Meaning.from_json(m) for m in _rows(d, "above")),
            kinds=tuple(Meaning.from_json(m) for m in _rows(d, "kinds")),
            words=held("held_by_words"),
            pictures=held("held_by_pictures"),
            places=held("held_by_places"),
            raw=d,
        )


@dataclass(frozen=True)
class ConceptName:
    """Another word for a concept. `tags` are the assets it means; a `keyword` or `merged-word` source is a search word."""

    text: str
    tags: str = ""
    source: str = "added"


@dataclass(frozen=True)
class CategoryNode:
    """One node of the tree concepts are browsed by."""

    key: str
    label: str
    parent: str = ""
    synsets: tuple[str, ...] = ()  # the WordNet meanings that belong under it


@dataclass(frozen=True)
class CategoryBook:
    """`GET /api/v1/categories`: the tree, a parent before its children, and the node of each concept placed."""

    version: int
    nodes: tuple[CategoryNode, ...]
    concepts: dict[int, str]


@dataclass(frozen=True)
class ColourEntry:
    """A canonical colour word served by `GET /api/v1/colours`."""

    name: str
    hex: str
    aliases: tuple[str, ...] = ()
    basic: bool = True

    @classmethod
    def from_json(cls, d: Json) -> ColourEntry:
        return cls(
            name=str(d["name"]),
            hex=str(d["hex"]),
            aliases=_strings(d, "aliases"),
            basic=bool(d.get("basic", True)),
        )


@dataclass(frozen=True)
class Colouring:
    """Which colours a thing may be repainted: any, or only `usual`, which empty means none."""

    concept_id: int
    any_colour: bool
    usual: tuple[str, ...] = ()


@dataclass(frozen=True)
class Material:
    """A material strata-taxonomy knows; its `concept_id` is what an app stores."""

    concept_id: int
    name: str
    family: str
    density_kg_m3: float | None = None
    friction: float | None = None
    restitution: float | None = None
    basis: str = "typical"
    source: str = ""

    @classmethod
    def from_json(cls, d: Json) -> Material:
        density = d.get("density_kg_m3")
        friction = d.get("friction")
        restitution = d.get("restitution")
        return cls(
            int(d["concept_id"]),
            str(d["name"]),
            str(d["family"]),
            None if density is None else float(density),
            None if friction is None else float(friction),
            None if restitution is None else float(restitution),
            str(d.get("basis") or "typical"),
            str(d.get("source") or ""),
        )


@dataclass(frozen=True)
class PlausibleMaterials:
    """What a thing can believably be made of: its main material, and each named part's."""

    main: tuple[Material, ...] = ()
    parts: tuple[tuple[str, tuple[Material, ...]], ...] = ()


@dataclass(frozen=True)
class PartFact:
    """One typical structural part of a concept (`whole` has `part` in `role`, optional `count` and `joint`)."""

    concept_id: int
    name: str
    role: str = ""
    count: int | None = None
    joint: str | None = None

    @classmethod
    def from_json(cls, d: Json) -> PartFact:
        return cls(
            concept_id=int(d["concept_id"]),
            name=str(d.get("name") or ""),
            role=str(d.get("role") or ""),
            count=None if d.get("count") is None else int(d["count"]),
            joint=_opt(d, "joint"),
        )


PartInput = tuple[int, str, int | None] | tuple[int, str, int | None, str | None]


@dataclass(frozen=True)
class WorldFacts:
    """Concept-level physical and behavioural world facts served on `/api/v1/concepts` and `.../world`."""

    variant: str = ""
    measure: str | None = None
    size_m: float | None = None
    mass_kg: float | None = None
    shape_hint: str | None = None
    restitution: float | None = None
    friction: float | None = None
    typical_materials: tuple[str, ...] = ()
    usual_colours: tuple[str, ...] = ()  # empty: not recorded; see `Colouring` for what may be repainted
    affordances: tuple[str, ...] = ()
    sound_actions: Mapping[str, str] = field(default_factory=dict[str, str])
    parts: tuple[PartFact, ...] = ()
    basis: str = "typical"
    source: str = ""
    material_family: str | None = None
    density_kg_m3: float | None = None
    wear_slot: str | None = None
    actions: tuple[str, ...] = ()
    states: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WorldFacts:
        sounds = cast("Json", d.get("sound_actions") or {})
        return cls(
            variant=str(d.get("variant") or ""),
            measure=_opt(d, "measure"),
            size_m=None if d.get("size_m") is None else float(d["size_m"]),
            mass_kg=None if d.get("mass_kg") is None else float(d["mass_kg"]),
            shape_hint=_opt(d, "shape_hint"),
            restitution=None if d.get("restitution") is None else float(d["restitution"]),
            friction=None if d.get("friction") is None else float(d["friction"]),
            material_family=_opt(d, "material_family"),
            density_kg_m3=None if d.get("density_kg_m3") is None else float(d["density_kg_m3"]),
            typical_materials=_strings(d, "typical_materials"),
            usual_colours=_strings(d, "usual_colours"),
            affordances=_strings(d, "affordances"),
            wear_slot=_opt(d, "wear_slot"),
            actions=_strings(d, "actions"),
            states=_strings(d, "states"),
            sound_actions={str(k): str(v) for k, v in sounds.items()},
            parts=tuple(PartFact.from_json(p) for p in _rows(d, "parts")),
            basis=str(d.get("basis") or "typical"),
            source=str(d.get("source") or ""),
        )

    def to_json(self, *, parts: Sequence[PartInput] | None = None) -> _types.WorldFactsIn:
        """Payload for `PUT /api/v1/concepts/{id}/world`. Pass `parts=None` to keep existing parts on the server."""
        body: _types.WorldFactsIn = {
            "measure": self.measure,
            "size_m": self.size_m,
            "mass_kg": self.mass_kg,
            "shape_hint": self.shape_hint,
            "restitution": self.restitution,
            "friction": self.friction,
            "material_family": self.material_family,
            "density_kg_m3": self.density_kg_m3,
            "typical_materials": list(self.typical_materials),
            "usual_colours": list(self.usual_colours),
            "affordances": list(self.affordances),
            "wear_slot": self.wear_slot,
            "actions": list(self.actions),
            "states": list(self.states),
            "sound_actions": dict(self.sound_actions),
            "basis": self.basis,
            "source": self.source,
        }
        if parts is not None:
            formatted: list[_types.PartIn] = []
            for p in parts:
                if len(p) == 4:
                    pid, role, count, joint = p
                else:
                    pid, role, count = p
                    joint = None
                formatted.append({"part_id": pid, "role": role, "count": count, "joint": joint})
            body["parts"] = formatted
        return body


@dataclass(frozen=True)
class WorldGap:
    """One concept or word-list item missing requested world-model fields."""

    concept_id: int
    name: str
    missing: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WorldGap:
        return cls(concept_id=int(d["concept_id"]), name=str(d["name"]), missing=_strings(d, "missing"))


@dataclass(frozen=True)
class WorldGapsReport:
    """Completeness report returned by `GET /api/v1/world/gaps`."""

    word_list: str | None
    required: tuple[str, ...]
    checked: int
    complete: int
    with_world: int
    gaps: tuple[WorldGap, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WorldGapsReport:
        return cls(
            word_list=_opt(d, "word_list"),
            required=_strings(d, "required"),
            checked=int(d["checked"]),
            complete=int(d["complete"]),
            with_world=int(d["with_world"]),
            gaps=tuple(WorldGap.from_json(g) for g in _rows(d, "gaps")),
        )


@dataclass(frozen=True)
class GameWorldSummary:
    """One made-up world strata-taxonomy keeps. `revision` is the newest published, None when there is none yet."""

    slug: str
    id: str
    name: str
    description: str = ""
    things: int = 0
    revision: int | None = None
    revisions: tuple[int, ...] = ()
    unpublished: bool = False

    @classmethod
    def from_json(cls, d: Json) -> GameWorldSummary:
        return cls(
            slug=str(d["slug"]),
            id=str(d["id"]),
            name=str(d["name"]),
            description=str(d.get("description") or ""),
            things=int(d["things"]),
            revision=None if d.get("revision") is None else int(d["revision"]),
            revisions=tuple(int(n) for n in d.get("revisions") or ()),
            unpublished=bool(d.get("unpublished")),
        )


@dataclass(frozen=True)
class ThingRef:
    """A thing in a game world: its id, what it is (a term of the `world` glossary) and its name, if it has one."""

    id: str
    kind: str
    name: str = ""

    @classmethod
    def from_json(cls, d: Json) -> ThingRef:
        return cls(id=str(d["id"]), kind=str(d["kind"]), name=str(d.get("name") or ""))


@dataclass(frozen=True)
class HolderStep:
    """One step out from a thing: `link` is `inside`, `on`, `partOf` or `attachedTo`."""

    link: str
    thing: ThingRef

    @classmethod
    def from_json(cls, d: Json) -> HolderStep:
        return cls(link=str(d["link"]), thing=ThingRef.from_json(d["thing"]))


@dataclass(frozen=True)
class Whereabouts:
    """What holds a thing, what holds that, and so on out to the world. `position` is (x, y, z) in metres on the
    world's axes, None when some step to it has not been measured."""

    thing: ThingRef
    chain: tuple[HolderStep, ...]
    position: tuple[float, float, float] | None
    sentence: str

    @classmethod
    def from_json(cls, d: Json) -> Whereabouts:
        at = cast("Json | None", d.get("position"))
        return cls(
            thing=ThingRef.from_json(d["thing"]),
            chain=tuple(HolderStep.from_json(s) for s in _rows(d, "chain")),
            position=(float(at["x"]), float(at["y"]), float(at["z"])) if at else None,
            sentence=str(d["sentence"]),
        )


@dataclass(frozen=True)
class ThingContents:
    """The items inside a thing, however deep. `status` is `known`, `empty` or `unknown` (nobody has said); `complete`
    is whether nothing in there is left unsaid."""

    thing: ThingRef
    status: str
    items: tuple[ThingRef, ...] = ()
    complete: bool = False

    @classmethod
    def from_json(cls, d: Json) -> ThingContents:
        return cls(
            thing=ThingRef.from_json(d["thing"]),
            status=str(d["status"]),
            items=tuple(ThingRef.from_json(r) for r in _rows(d, "items")),
            complete=bool(d["complete"]),
        )


@dataclass(frozen=True)
class RouteLeg:
    """One link of a route. `turn` is `start`, `straight`, `left`, `right` or `back`; `along` is the way's name."""

    link: ThingRef
    to: ThingRef
    metres: float
    turn: str
    along: str

    @classmethod
    def from_json(cls, d: Json) -> RouteLeg:
        return cls(
            link=ThingRef.from_json(d["link"]),
            to=ThingRef.from_json(d["to"]),
            metres=float(d["metres"]),
            turn=str(d["turn"]),
            along=str(d["along"]),
        )


@dataclass(frozen=True)
class Route:
    """The shortest way between two places for one travel mode. With no way there, `found` is False and `legs` empty."""

    start: ThingRef
    end: ThingRef
    mode: str
    found: bool
    metres: float
    legs: tuple[RouteLeg, ...]
    sentence: str

    @classmethod
    def from_json(cls, d: Json) -> Route:
        return cls(
            start=ThingRef.from_json(d["start"]),
            end=ThingRef.from_json(d["end"]),
            mode=str(d["mode"]),
            found=bool(d["found"]),
            metres=float(d["metres"]),
            legs=tuple(RouteLeg.from_json(x) for x in _rows(d, "legs")),
            sentence=str(d["sentence"]),
        )


@dataclass(frozen=True)
class WordListEntry:
    """A word list membership entry on `WordRecord`."""

    list: str
    id: str
    fields: Mapping[str, str] = field(default_factory=dict[str, str])

    @classmethod
    def from_json(cls, d: Json) -> WordListEntry:
        return cls(list=str(d["list"]), id=str(d["id"]), fields=_fields(d))


@dataclass(frozen=True)
class WordRecord:
    """One word returned by `GET /api/v1/words`."""

    word: str
    ipa: str | None = None
    sounds: tuple[str, ...] = ()
    rhyme: str | None = None
    spellings: tuple[str, ...] = ()
    syllables: int | None = None
    pictured: bool = False
    british: str | None = None
    lists: tuple[WordListEntry, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WordRecord:
        syll = d.get("syllables")
        return cls(
            word=str(d["word"]),
            ipa=_opt(d, "ipa"),
            sounds=_strings(d, "sounds"),
            rhyme=_opt(d, "rhyme"),
            spellings=_strings(d, "spellings"),
            syllables=None if syll is None else int(syll),
            pictured=bool(d.get("pictured", False)),
            british=_opt(d, "british"),
            lists=tuple(WordListEntry.from_json(e) for e in _rows(d, "lists")),
        )


@dataclass(frozen=True)
class WordPage:
    """One page from `GET /api/v1/words`."""

    items: tuple[WordRecord, ...]
    next: str | None = None
    total: int | None = None

    @classmethod
    def from_json(cls, d: Json) -> WordPage:
        total = d.get("total")
        return cls(
            items=tuple(WordRecord.from_json(w) for w in _rows(d, "items")),
            next=_opt(d, "next"),
            total=None if total is None else int(total),
        )


@dataclass(frozen=True)
class WordLinks:
    """Phonetically linked words returned by `GET /api/v1/words/links`."""

    word: str
    sounds: tuple[str, ...] = ()
    rhymes: tuple[str, ...] = ()
    same_start: tuple[str, ...] = ()
    same_end: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WordLinks:
        return cls(
            word=str(d["word"]),
            sounds=_strings(d, "sounds"),
            rhymes=_strings(d, "rhymes"),
            same_start=_strings(d, "same_start"),
            same_end=_strings(d, "same_end"),
        )


@dataclass(frozen=True)
class PronunciationVariant:
    gloss: str
    ipa: str

    @classmethod
    def from_json(cls, d: Json) -> PronunciationVariant:
        return cls(gloss=str(d["gloss"]), ipa=str(d["ipa"]))


@dataclass(frozen=True)
class WordPronunciation:
    word: str
    ipa: str | None = None
    source: str | None = None
    variants: tuple[PronunciationVariant, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> WordPronunciation:
        return cls(
            word=str(d["word"]),
            ipa=_opt(d, "ipa"),
            source=_opt(d, "source"),
            variants=tuple(PronunciationVariant.from_json(v) for v in _rows(d, "variants")),
        )


@dataclass(frozen=True)
class Pronunciation:
    """British pronunciation response returned by `GET /api/v1/pronunciations`."""

    text: str
    status: str
    ipa: str | None = None
    words: tuple[WordPronunciation, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> Pronunciation:
        return cls(
            text=str(d["text"]),
            status=str(d["status"]),
            ipa=_opt(d, "ipa"),
            words=tuple(WordPronunciation.from_json(w) for w in _rows(d, "words")),
        )


@dataclass(frozen=True)
class Concept:
    """A thing apps have assets of. An app keeps `id` beside its asset and reads the rest from here. `merged` are older
    ids that are now this one, each with the tags of the assets it meant."""

    id: int
    name: str
    heading: str = ""
    plural: str = ""
    kind: str = "illustration"
    category: str = ""
    subject_group: str = ""
    meaning: str = ""
    description: str = ""
    variants: str = ""
    names: tuple[ConceptName, ...] = ()
    merged: Mapping[int, str] = field(default_factory=dict[int, str])
    world: WorldFacts | None = None
    world_variants: Mapping[str, WorldFacts] = field(default_factory=dict[str, WorldFacts])
    pronunciation: str | None = None
    kind_of: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> Concept:
        texts = ("heading", "plural", "category", "subject_group", "meaning", "description", "variants")
        raw_world = d.get("world")
        raw_variants = cast("dict[str, Json]", d.get("world_variants") or {})
        return cls(
            id=int(d["id"]),
            name=str(d["name"]),
            kind=str(d.get("kind") or "illustration"),
            names=tuple(
                ConceptName(str(n["text"]), str(n.get("tags") or ""), str(n.get("source") or "added"))
                for n in _rows(d, "names")
            ),
            merged={int(k): str(v) for k, v in cast("Json", d.get("merged") or {}).items()},
            pronunciation=_opt(d, "pronunciation"),
            kind_of=_strings(d, "kind_of"),
            world=None if raw_world is None else WorldFacts.from_json(cast("Json", raw_world)),
            world_variants={str(k): WorldFacts.from_json(v) for k, v in raw_variants.items()},
            **{k: str(d.get(k) or "") for k in texts},
        )


@dataclass(frozen=True)
class ConceptBook:
    """Every concept, and the version to compare with `concepts_version()` before reading it again."""

    version: int
    concepts: tuple[Concept, ...]
    # What every name means, as the service settles it: name -> (concept id, the tags it stands for). Empty from an
    # older service, when `name_table` over `concepts` says the same.
    called: Mapping[str, tuple[int, str]] = field(default_factory=dict[str, "tuple[int, str]"])


class _Name(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def tags(self) -> str: ...
    @property
    def source(self) -> str: ...


class Named(Protocol):
    """What `name_table` reads of a concept: a `Concept`, or a server's own shape of one."""

    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def heading(self) -> str: ...
    @property
    def plural(self) -> str: ...
    @property
    def names(self) -> Sequence[_Name]: ...


def name_table(concepts: Iterable[Named]) -> dict[str, tuple[int, str]]:
    """What each name means: a heading wins over a name, a name over a plural, a plural over another name, and the older
    concept wins a tie. Only another name stands for tags; a `keyword` or `merged-word` never answers. strata-taxonomy
    serves this table, so every app reads a name the same way."""
    ordered = sorted(concepts, key=lambda c: c.id)
    called: dict[str, tuple[int, str]] = {}
    for column in ("heading", "name", "plural"):
        for c in ordered:
            if text := str(getattr(c, column)):
                called.setdefault(text.lower(), (c.id, ""))
    for c in ordered:
        tagged = {n.text.lower(): n.tags for n in c.names if n.source not in ("keyword", "merged-word")}
        for text, tags in tagged.items():
            called.setdefault(text, (c.id, tags))
        # A plural that is also a name with tags ("paw prints") means those assets.
        plural = c.plural.lower()
        own = (c.heading.lower(), c.name.lower())  # a heading or name stays the thing itself
        if plural in tagged and plural not in own and called.get(plural) == (c.id, ""):
            called[plural] = (c.id, tagged[plural])
    return called


@dataclass(frozen=True)
class Place:
    """A country, continent or nation. `name` is what it is called first; `common` are the everyday words for it."""

    name: str
    kind: str = "country"
    id: str = ""
    iso2: str = ""
    iso3: str = ""
    type: str = ""
    status: str = ""
    preferred: tuple[str, ...] = ()
    official: tuple[str, ...] = ()
    short: tuple[str, ...] = ()
    alias: tuple[str, ...] = ()
    common: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, d: Json) -> Place:
        return cls(
            name=str(d["name"]),
            kind=str(d.get("kind") or "country"),
            id=str(d.get("id") or ""),
            iso2=str(d.get("iso2") or ""),
            iso3=str(d.get("iso3") or ""),
            type=str(d.get("type") or ""),
            status=str(d.get("status") or ""),
            preferred=_strings(d, "preferred"),
            official=_strings(d, "official"),
            short=_strings(d, "short"),
            alias=_strings(d, "alias"),
            common=_strings(d, "common"),
        )


@dataclass(frozen=True)
class Near:
    """A concept near a request, by its words and its meaning together, best first. `distance` is cosine distance in
    meaning (0 the same, up to 2), None when meaning could not be looked up; `close` is the service's word on whether
    that is near enough to count; `words` says a word of the request is among the concept's own."""

    concept_id: int
    name: str
    distance: float | None
    close: bool
    words: bool = False


@dataclass(frozen=True)
class Understood:
    """What a request means. `concept_id` and `tags` are the thing and the variant of it, when a name said so (`how` is
    "name", or "variant" for words round a name, as in "sliced apple"). `nearest` are concepts near in meaning, asked
    for with `meaning=True`; `meaning_available` is False when meaning could not be looked up, and `nearest` is then
    ranked by words alone, so none is not "nothing is near". `place` is a country or continent the request names."""

    request: str
    concept_id: int | None = None
    tags: str = ""
    how: str = ""
    nearest: tuple[Near, ...] = ()
    meaning_available: bool = True
    place: Place | None = None

    @classmethod
    def from_json(cls, d: Json) -> Understood:
        place = d.get("place")
        return cls(
            request=str(d["request"]),
            concept_id=None if d.get("concept_id") is None else int(d["concept_id"]),
            tags=str(d.get("tags") or ""),
            how=str(d.get("how") or ""),
            nearest=tuple(
                Near(
                    int(n["concept_id"]),
                    str(n["name"]),
                    None if n.get("distance") is None else float(n["distance"]),
                    bool(n.get("close")),
                    bool(n.get("words")),
                )
                for n in _rows(d, "nearest")
            ),
            meaning_available=bool(d.get("meaning_available", True)),
            place=None if place is None else Place.from_json(cast("Json", place)),
        )


@dataclass(frozen=True)
class Ensured:
    """`tags` are what the name asked for stands for."""

    concept: Concept
    tags: str
    created: bool


class TaxonomyClient:
    """Typed client around `ServiceClient` for strata-taxonomy's `/api/v1`."""

    def __init__(
        self,
        base_url: str | Callable[[], str] = ENV_URL,
        *,
        app: str | None = None,
        timeout: float = 30,
        retries: int = 2,
        backoff_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = ServiceClient(
            base_url, app=app, timeout=timeout, retries=retries, backoff_s=backoff_s, sleep=sleep
        )

    def url(self) -> str:
        return self._http.url()

    def available(self, timeout: float = 2.0) -> bool:
        return self._http.available(timeout=timeout)

    def lists(self) -> tuple[ListSummary, ...]:
        return tuple(ListSummary.from_json(d) for d in cast("list[Json]", self._http.get("/api/v1/lists")))

    def word_list(self, name: str) -> WordList:
        """A whole list: `pictures`, `picture-words`, `spelling-words`, `priority-words` (`lists()` says which exist)."""
        return WordList.from_json(cast("Json", self._http.get(f"/api/v1/lists/{urllib.parse.quote(name, safe='')}")))

    def concepts(self) -> ConceptBook:
        d = cast("Json", self._http.get("/api/v1/concepts"))
        called = cast("dict[str, list[Any]]", d.get("called") or {})
        return ConceptBook(
            int(d["version"]),
            tuple(Concept.from_json(c) for c in _rows(d, "concepts")),
            {name: (int(hit[0]), str(hit[1])) for name, hit in called.items()},
        )

    def understand(
        self, request: str, *, among: Collection[int] | None = None, meaning: bool = True, limit: int = 5
    ) -> Understood:
        """What a request means. `among` keeps `nearest` to these concept ids (what an app has assets of); with
        `meaning=False` only names are read, which needs no model."""
        body: Json = {"request": request, "meaning": meaning, "limit": limit}
        if among is not None:
            body["among"] = sorted(among)
        return Understood.from_json(cast("Json", self._http.post("/api/v1/understand", body)))

    def places(self) -> tuple[Place, ...]:
        return tuple(Place.from_json(p) for p in cast("list[Json]", self._http.get("/api/v1/places")))

    def concepts_version(self) -> int:
        return int(cast("Json", self._http.get("/api/v1/concepts/version"))["version"])

    def concept(self, concept_id: int) -> Concept:
        return Concept.from_json(cast("Json", self._http.get(f"/api/v1/concepts/{concept_id}")))

    def ensure_concept(
        self, name: str, *, names: Sequence[ConceptName] = (), strict: bool = False, **fields: str
    ) -> Ensured:
        """The concept of this name, made if there is none. `fields` (`heading`, `plural`, `kind`, `category`,
        `meaning`, `description`, `variants`, `subject_group`) fill blanks and never overwrite. `strict` matches an
        existing concept by its own name or heading only."""
        body: Json = {"name": name, "names": [asdict(n) for n in names], "strict": strict, **fields}
        d = cast("Json", self._http.post("/api/v1/concepts", body))
        return Ensured(Concept.from_json(cast("Json", d["concept"])), str(d.get("tags") or ""), bool(d["created"]))

    def change_concept(self, concept_id: int, **fields: str) -> Concept:
        """Replace the given fields (`name`, `heading`, `plural`, `description`, ...); the rest are left."""
        d = self._http.call("PATCH", f"/api/v1/concepts/{concept_id}", fields)
        return Concept.from_json(cast("Json", d))

    def add_concept_name(self, concept_id: int, name: ConceptName) -> Concept:
        return Concept.from_json(cast("Json", self._http.post(f"/api/v1/concepts/{concept_id}/names", asdict(name))))

    def remove_concept_name(self, concept_id: int, text: str) -> Concept:
        d = self._http.call("DELETE", f"/api/v1/concepts/{concept_id}/names", params={"text": text})
        return Concept.from_json(cast("Json", d))

    def merge_concepts(self, concept_id: int, other: int, tags: Sequence[str] = ()) -> Concept:
        body: Json = {"other": other, "tags": list(tags)}
        return Concept.from_json(cast("Json", self._http.post(f"/api/v1/concepts/{concept_id}/merge", body)))

    def categories(self) -> CategoryBook:
        """The browsing tree and which node each concept is in."""
        d = cast("Json", self._http.get("/api/v1/categories"))
        return CategoryBook(
            int(d["version"]),
            tuple(
                CategoryNode(str(n["key"]), str(n["label"]), str(n.get("parent") or ""), _strings(n, "synsets"))
                for n in _rows(d, "nodes")
            ),
            {int(k): str(v) for k, v in cast("dict[str, Any]", d.get("concepts") or {}).items()},
        )

    def colours(self) -> tuple[ColourEntry, ...]:
        """The canonical colour vocabulary (names, hex codes, aliases)."""
        rows = cast("list[Json]", self._http.get("/api/v1/colours"))
        return tuple(ColourEntry.from_json(r) for r in rows)

    def colouring(self, concept_ids: Sequence[int]) -> tuple[Colouring, ...]:
        """What each thing may be repainted, in the order asked."""
        found: list[Colouring] = []
        for start in range(0, len(concept_ids), 100):  # an address has a length limit
            query = urlencode([("concept", i) for i in concept_ids[start : start + 100]])
            rows = cast("list[Json]", self._http.get(f"/api/v1/colouring?{query}"))
            found += [Colouring(int(r["concept_id"]), bool(r["any_colour"]), _strings(r, "usual")) for r in rows]
        return tuple(found)

    def materials(self, family: str = "") -> tuple[Material, ...]:
        """Every material, or those of one family ("wood")."""
        query = f"?{urlencode({'family': family})}" if family else ""
        rows = cast("list[Json]", self._http.get(f"/api/v1/materials{query}"))
        return tuple(Material.from_json(r) for r in rows)

    def plausible_materials(self, concept_id: int) -> PlausibleMaterials:
        """What `concept_id` can believably be made of; empty when nothing is recorded."""
        d = cast("Json", self._http.get(f"/api/v1/concepts/{concept_id}/materials"))
        return PlausibleMaterials(
            main=tuple(Material.from_json(m) for m in d.get("main", [])),
            parts=tuple((str(k), tuple(Material.from_json(m) for m in v)) for k, v in d.get("parts", {}).items()),
        )

    def world(self, concept_id: int) -> tuple[WorldFacts, ...]:
        """All world-fact records for a concept (default `variant=''` plus any variant overrides)."""
        return tuple(
            WorldFacts.from_json(w) for w in cast("list[Json]", self._http.get(f"/api/v1/concepts/{concept_id}/world"))
        )

    def set_world(
        self,
        concept_id: int,
        facts: WorldFacts,
        *,
        variant: str = "",
        parts: Sequence[PartInput] | None = None,
    ) -> WorldFacts:
        """Create or replace world facts for `(concept_id, variant)`. Leave `parts=None` to keep existing parts."""
        params = {"variant": variant} if variant else None
        payload = cast("Json", facts.to_json(parts=parts))
        d = self._http.call("PUT", f"/api/v1/concepts/{concept_id}/world", payload, params=params)
        return WorldFacts.from_json(cast("Json", d))

    def delete_world(self, concept_id: int, *, variant: str = "") -> None:
        """Delete world facts for `(concept_id, variant)`."""
        params = {"variant": variant} if variant else None
        self._http.call("DELETE", f"/api/v1/concepts/{concept_id}/world", params=params)

    def world_gaps(
        self,
        *,
        word_list: str | None = None,
        require: Sequence[str] = (),
    ) -> WorldGapsReport:
        """Check which concepts or word-list items are missing requested world-model fields."""
        params: list[tuple[str, str]] = []
        if word_list:
            params.append(("list", word_list))
        for field_name in require:
            params.append(("require", field_name))
        query = f"?{urlencode(params)}" if params else ""
        return WorldGapsReport.from_json(cast("Json", self._http.get(f"/api/v1/world/gaps{query}")))

    def words(
        self,
        *,
        sound: str = "",
        where: str = "any",
        rhymes_with: str = "",
        starts_like: str = "",
        ends_like: str = "",
        spelling: str = "",
        syllables: int | None = None,
        word_list: str | None = None,
        level: int | None = None,
        phase: str | None = None,
        max_age: float | None = None,
        pictured: bool | None = None,
        american: bool = False,
        after: str | None = None,
        limit: int = 50,
    ) -> WordPage:
        """Search learner words by sound, rhyme, spelling, syllables, list, phase, age or picture."""
        query: dict[str, str | int | float] = {"where": where, "limit": limit}
        if sound:
            query["sound"] = sound
        if rhymes_with:
            query["rhymes_with"] = rhymes_with
        if starts_like:
            query["starts_like"] = starts_like
        if ends_like:
            query["ends_like"] = ends_like
        if spelling:
            query["spelling"] = spelling
        if syllables is not None:
            query["syllables"] = syllables
        if word_list is not None:
            query["list"] = word_list
        if level is not None:
            query["level"] = level
        if phase is not None:
            query["phase"] = phase
        if max_age is not None:
            query["max_age"] = max_age
        if pictured is not None:
            query["pictured"] = "true" if pictured else "false"
        if american:
            query["american"] = "true"
        if after is not None:
            query["after"] = after
        return WordPage.from_json(cast("Json", self._http.get(f"/api/v1/words?{urlencode(query)}")))

    def word_links(
        self,
        word: str,
        *,
        pictured: bool | None = None,
        max_age: float | None = None,
        limit: int = 20,
    ) -> WordLinks:
        query: dict[str, str | int | float] = {"word": word, "limit": limit}
        if pictured is not None:
            query["pictured"] = "true" if pictured else "false"
        if max_age is not None:
            query["max_age"] = max_age
        return WordLinks.from_json(cast("Json", self._http.get(f"/api/v1/words/links?{urlencode(query)}")))

    def pronunciation(self, text: str, *, meaning: str = "") -> Pronunciation:
        params = {"text": text, **({"meaning": meaning} if meaning else {})}
        return Pronunciation.from_json(cast("Json", self._http.get("/api/v1/pronunciations", params=params)))

    def find(self, name: str) -> Found:
        return Found.from_json(cast("Json", self._http.get("/api/v1/find", params={"name": name})))

    def meaning(self, meaning_id: str) -> MeaningDetail:
        path = f"/api/v1/meanings/{urllib.parse.quote(meaning_id, safe='')}"
        return MeaningDetail.from_json(cast("Json", self._http.get(path)))

    def game_worlds(self) -> tuple[GameWorldSummary, ...]:
        """The made-up worlds kept there. They say nothing about the real world: `world()` is for that."""
        return tuple(GameWorldSummary.from_json(d) for d in cast("list[Json]", self._http.get("/api/v1/game-worlds")))

    def game_world(self, slug: str, *, revision: int | None = None) -> Json:
        """A world's whole JSON-LD document. A revision never changes, so one asked for by number may be kept."""
        return cast("Json", self._ask_world(slug, "document", revision))

    def where_in_world(self, slug: str, thing: str, *, revision: int | None = None) -> Whereabouts:
        """What a thing (its id, name or address) is in, on or part of, out to the world."""
        return Whereabouts.from_json(cast("Json", self._ask_world(slug, "where", revision, thing=thing)))

    def contents_in_world(self, slug: str, thing: str, *, revision: int | None = None) -> ThingContents:
        """What is inside a thing in the world as published; what a player has moved since is the game's to add."""
        return ThingContents.from_json(cast("Json", self._ask_world(slug, "contents", revision, thing=thing)))

    def route_in_world(
        self, slug: str, start: str, end: str, *, mode: str = "walking", revision: int | None = None
    ) -> Route:
        """The way from one place to another, `walking` or `driving`, with its turns."""
        found = self._ask_world(slug, "route", revision, start=start, end=end, mode=mode)
        return Route.from_json(cast("Json", found))

    def _ask_world(self, slug: str, question: str, revision: int | None, **params: str) -> Any:
        if revision is not None:
            params["revision"] = str(revision)
        return self._http.get(f"/api/v1/game-worlds/{urllib.parse.quote(slug, safe='')}/{question}", params=params)


TAXONOMY_V1_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/api/v1/categories"): "categories",
    ("GET", "/api/v1/colouring"): "colouring",
    ("GET", "/api/v1/colours"): "colours",
    ("GET", "/api/v1/concepts"): "concepts",
    ("POST", "/api/v1/concepts"): "ensure_concept",
    ("GET", "/api/v1/concepts/version"): "concepts_version",
    ("GET", "/api/v1/concepts/{id}"): "concept",
    ("PATCH", "/api/v1/concepts/{id}"): "change_concept",
    ("GET", "/api/v1/concepts/{id}/materials"): "plausible_materials",
    ("POST", "/api/v1/concepts/{id}/merge"): "merge_concepts",
    ("POST", "/api/v1/concepts/{id}/names"): "add_concept_name",
    ("DELETE", "/api/v1/concepts/{id}/names"): "remove_concept_name",
    ("GET", "/api/v1/concepts/{id}/world"): "world",
    ("PUT", "/api/v1/concepts/{id}/world"): "set_world",
    ("DELETE", "/api/v1/concepts/{id}/world"): "delete_world",
    ("GET", "/api/v1/find"): "find",
    ("GET", "/api/v1/game-worlds"): "game_worlds",
    ("GET", "/api/v1/game-worlds/{slug}/contents"): "contents_in_world",
    ("GET", "/api/v1/game-worlds/{slug}/document"): "game_world",
    ("GET", "/api/v1/game-worlds/{slug}/route"): "route_in_world",
    ("GET", "/api/v1/game-worlds/{slug}/where"): "where_in_world",
    ("GET", "/api/v1/lists"): "lists",
    ("GET", "/api/v1/lists/{name}"): "word_list",
    ("GET", "/api/v1/materials"): "materials",
    ("GET", "/api/v1/meanings/{id}"): "meaning",
    ("GET", "/api/v1/places"): "places",
    ("GET", "/api/v1/pronunciations"): "pronunciation",
    ("POST", "/api/v1/understand"): "understand",
    ("GET", "/api/v1/words"): "words",
    ("GET", "/api/v1/words/links"): "word_links",
    ("GET", "/api/v1/world/gaps"): "world_gaps",
}

TAXONOMY_SCHEMA_MODELS: dict[str, type] = {
    "Categories": CategoryBook,
    "ColourEntry": ColourEntry,
    "Node": CategoryNode,
    "Colouring": Colouring,
    "ConceptOut": Concept,
    "Ensured": Ensured,
    "Found": Found,
    "FoundPicture": FoundPicture,
    "GameWorldSummary": GameWorldSummary,
    "HolderStep": HolderStep,
    "ListItem": ListItem,
    "ListSummary": ListSummary,
    "ListedWord": ListedWord,
    "Material": Material,
    "Near": Near,
    "Page_Word_": WordPage,
    "PartOut": PartFact,
    "Place": Place,
    "Plausible": PlausibleMaterials,
    "Route": Route,
    "RouteLeg": RouteLeg,
    "Said": Pronunciation,
    "SaidWord": WordPronunciation,
    "ThingContents": ThingContents,
    "ThingRef": ThingRef,
    "Understood": Understood,
    "Variation": PronunciationVariant,
    "Whereabouts": Whereabouts,
    "Word": WordRecord,
    "WordList": WordList,
    "WorldFactsOut": WorldFacts,
    "WorldGap": WorldGap,
    "WorldGapsReport": WorldGapsReport,
}


def available(*, timeout: float = 2.0, app: str | None = None) -> bool:
    return TaxonomyClient(app=app).available(timeout=timeout)


def lists(*, app: str | None = None) -> tuple[ListSummary, ...]:
    return TaxonomyClient(app=app).lists()


def word_list(name: str, *, app: str | None = None) -> WordList:
    return TaxonomyClient(app=app).word_list(name)


def find(name: str, *, app: str | None = None) -> Found:
    return TaxonomyClient(app=app).find(name)


def meaning(meaning_id: str, *, app: str | None = None) -> MeaningDetail:
    return TaxonomyClient(app=app).meaning(meaning_id)
