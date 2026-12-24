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
from typing import Any, cast

from strata_python.client import Json, Rejected, ServiceClient, Unavailable, env_url

DEFAULT_URL = "http://127.0.0.1:8378"
ENV_URL = env_url("STRATA_TAXONOMY_URL", DEFAULT_URL)

__all__ = [
    "DEFAULT_URL",
    "ENV_URL",
    "Concept",
    "ConceptBook",
    "ConceptName",
    "Ensured",
    "Found",
    "FoundPicture",
    "ListItem",
    "ListSummary",
    "ListedWord",
    "Meaning",
    "MeaningDetail",
    "Rejected",
    "TaxonomyClient",
    "Unavailable",
    "WordList",
    "available",
    "find",
    "lists",
    "meaning",
    "missing",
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

    @classmethod
    def from_json(cls, d: Json) -> ListSummary:
        return cls(
            name=str(d["name"]), domain=str(d["domain"]), items=int(d["items"]), version=str(d["version"]), raw=d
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

    @classmethod
    def from_json(cls, d: Json) -> WordList:
        meanings = cast("dict[str, Json]", d.get("meanings") or {})
        return cls(
            name=str(d["name"]),
            version=str(d["version"]),
            items=tuple(ListItem.from_json(i) for i in _rows(d, "items")),
            meanings={k: Meaning.from_json(m) for k, m in meanings.items()},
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

    @classmethod
    def from_json(cls, d: Json) -> Concept:
        texts = ("heading", "plural", "category", "subject_group", "meaning", "description", "variants")
        return cls(
            id=int(d["id"]),
            name=str(d["name"]),
            kind=str(d.get("kind") or "illustration"),
            names=tuple(
                ConceptName(str(n["text"]), str(n.get("tags") or ""), str(n.get("source") or "added"))
                for n in _rows(d, "names")
            ),
            merged={int(k): str(v) for k, v in cast("Json", d.get("merged") or {}).items()},
            **{k: str(d.get(k) or "") for k in texts},
        )


@dataclass(frozen=True)
class ConceptBook:
    """Every concept, and the version to compare with `concepts_version()` before reading it again."""

    version: int
    concepts: tuple[Concept, ...]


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
        return ConceptBook(int(d["version"]), tuple(Concept.from_json(c) for c in _rows(d, "concepts")))

    def concepts_version(self) -> int:
        return int(cast("Json", self._http.get("/api/v1/concepts/version"))["version"])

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

    def merge_concepts(self, concept_id: int, other: int, tags: Sequence[str] = ()) -> Concept:
        body: Json = {"other": other, "tags": list(tags)}
        return Concept.from_json(cast("Json", self._http.post(f"/api/v1/concepts/{concept_id}/merge", body)))

    def find(self, name: str) -> Found:
        return Found.from_json(cast("Json", self._http.get("/api/v1/find", params={"name": name})))

    def meaning(self, meaning_id: str) -> MeaningDetail:
        path = f"/api/v1/meanings/{urllib.parse.quote(meaning_id, safe='')}"
        return MeaningDetail.from_json(cast("Json", self._http.get(path)))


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
