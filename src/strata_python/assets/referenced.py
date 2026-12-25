"""An asset library whose words are strata-taxonomy's. Needs the db extra (`strata-python[db]`).

An app keeps no names of its own: its concepts table is an id the app's rows point at and `ref`, the id of the concept
in strata-taxonomy, which holds the names, variants, category and meaning.

    class Concept(RefRow, Base):
        __tablename__ = "concepts"

    VOCABULARY = Vocabulary(TaxonomyClient(app="etch"))
    PICTURES = ReferencedLibrary(Concept, Picture, Decision, VOCABULARY, noun="picture", slot=(Picture.look,))
    PICTURES.find(db, "motor car")
    PICTURES.hold(db, "flag of wales", category="flag")     # the row to file a new asset under

The concepts are read whole and held in memory, never stored: at most every `every` seconds the version is compared and
they are read again when it moved. While strata-taxonomy is down the copy in memory goes on answering; a process that
has none yet raises `Unavailable`."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Integer, Select, and_, false, or_, select
from sqlalchemy.orm import InstrumentedAttribute, Mapped, MappedAsDataclass, Session, mapped_column

from strata_python.assets.names import clean_name
from strata_python.assets.store import AssetLibrary, AssetRow, DecisionRow, starts_a_word
from strata_python.clients.taxonomy import (
    Concept,
    ConceptName,
    Near,
    Rejected,
    TaxonomyClient,
    Unavailable,
    Understood,
    name_table,
)

MAX_PARSED = 5000  # phrases remembered between changes to the concepts


class RefRow(MappedAsDataclass, kw_only=True):
    """A concept as an app keeps it: which one it is in strata-taxonomy."""

    id: Mapped[int] = mapped_column(Integer, primary_key=True, init=False)
    ref: Mapped[int] = mapped_column(Integer, unique=True)


def _starts(text: str, word: str) -> bool:
    return f" {text.lower().replace('-', ' ')}".find(f" {word}") >= 0


@dataclass
class _Index:
    version: int
    client: TaxonomyClient  # who said all this, so a phrase is read by the same one
    by_id: dict[int, Concept] = field(default_factory=dict[int, Concept])
    alias_of: dict[int, int] = field(default_factory=dict[int, int])  # a merged id: the one it is now
    called: dict[str, tuple[int, str]] = field(default_factory=dict[str, tuple[int, str]])
    # Phrases no name is, as strata-taxonomy read them: kept until the concepts change.
    parsed: dict[str, tuple[int, str] | None] = field(default_factory=dict[str, "tuple[int, str] | None"])


def _index(
    client: TaxonomyClient,
    version: int,
    concepts: Iterable[Concept],
    called: Mapping[str, tuple[int, str]] | None = None,
) -> _Index:
    out = _Index(version, client)
    ordered = sorted(concepts, key=lambda c: c.id)
    for c in ordered:
        out.by_id[c.id] = c
        out.alias_of |= dict.fromkeys(c.merged, c.id)
    out.called = dict(called) if called else name_table(ordered)  # strata-taxonomy's table, where it serves one
    return out


class Vocabulary:
    """strata-taxonomy's concepts, held in memory and read again when they change. Safe to share between threads."""

    def __init__(
        self, client: TaxonomyClient, *, every: float = 15, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.client, self.every, self._clock = client, every, clock
        self._lock = threading.Lock()
        self._held: _Index | None = None
        self._asked = 0.0

    def use(self, client: TaxonomyClient) -> None:
        """Ask this client instead, forgetting what the last one said."""
        with self._lock:
            self.client, self._held = client, None
        self.stale()

    def stale(self) -> None:
        """Ask again on the next read: after writing, or in a test."""
        self._asked = float("-inf")

    def _index(self) -> _Index:
        held = self._held
        if held is not None and self._clock() - self._asked < self.every:
            return held
        # One thread asks. While there is a copy to answer from, the others do not wait on the service for it.
        if not self._lock.acquire(blocking=held is None) and held is not None:
            return held
        try:
            held, now = self._held, self._clock()
            if held is not None and now - self._asked < self.every:
                return held
            try:
                if held is None or self.client.concepts_version() != held.version:
                    client = self.client
                    book = client.concepts()
                    held = self._held = _index(client, book.version, book.concepts, book.called)
            except (Unavailable, Rejected):
                if held is None:
                    raise
            self._asked = now
            return held
        finally:
            self._lock.release()

    def get(self, ref: int) -> Concept:
        """The concept an id means now, following merges. KeyError when strata-taxonomy has none."""
        index = self._index()
        found = index.by_id.get(index.alias_of.get(ref, ref))
        if found is None:
            raise KeyError(f"strata-taxonomy has no concept {ref}.")
        return found

    def all(self) -> list[Concept]:
        return list(self._index().by_id.values())

    def named(self, name: str, *, parse: bool = True) -> tuple[Concept, str] | None:
        """The concept a name means and the tags the name stands for. A phrase that is no name ("sliced apple") is put
        to strata-taxonomy unless `parse` is False, as a caller about to make a concept of the name wants. A name is
        answered from the copy here, so it needs no call and goes on working while the service is down."""
        index = self._index()
        text = clean_name(name)
        hit = index.called.get(text)
        if hit is None and parse and " " in text:
            hit = self._read(index, text)
        if hit is None:
            return None
        found = index.by_id.get(index.alias_of.get(hit[0], hit[0]))
        return (found, hit[1]) if found else None

    def _read(self, index: _Index, text: str) -> tuple[int, str] | None:
        if text in index.parsed:
            return index.parsed[text]
        try:
            got = index.client.understand(text, meaning=False)
        except (Unavailable, Rejected):
            return None  # not kept: ask again when it is back
        hit = None if got.concept_id is None else (got.concept_id, got.tags)
        if len(index.parsed) < MAX_PARSED:
            index.parsed[text] = hit
        return hit

    def near(self, request: str, *, among: Iterable[int], limit: int = 5) -> Understood:
        """strata-taxonomy's reading of a request, with the concepts of `among` nearest to it in meaning."""
        return self.client.understand(request, among=set(among), meaning=True, limit=limit)

    def refs(self, concept: Concept) -> list[int]:
        """Every id that means this concept, so that rows filed before a merge are still found."""
        return [concept.id, *concept.merged]

    def starting(self, word: str) -> dict[str, list[int]]:
        """The ids of concepts that have a word starting with `word`, by the tags that word stands for ("": any)."""
        out: dict[str, list[int]] = {}
        for c in self.all():
            words = (c.name, c.heading, c.plural, c.category)
            if any(_starts(t, word) for t in words):
                out.setdefault("", []).extend(self.refs(c))
                continue
            for tags in {n.tags for n in c.names if _starts(n.text, word)}:
                out.setdefault(tags, []).extend(self.refs(c))
        return out

    def ensure(self, name: str, *, names: Sequence[ConceptName] = (), strict: bool = False, **fields: str) -> Concept:
        made = self.client.ensure_concept(name, names=names, strict=strict, **fields)
        self.learn(made.concept)
        return made.concept

    def learn(self, concept: Concept) -> None:
        """Take a concept a write just answered with, without reading them all again. The version held is left as it
        was, so the next check still reads whatever else changed."""
        with self._lock:
            if self._held is not None:
                others = [c for i, c in self._held.by_id.items() if i != concept.id and i not in concept.merged]
                self._held = _index(self._held.client, self._held.version, [*others, concept])

    def tell(self, name: str, *, names: Sequence[ConceptName] = (), **fields: str) -> tuple[Concept, str]:
        """The concept of this name and the tags the name stands for, telling strata-taxonomy only what it does not
        have: the concept itself, a blank field or a name."""
        hit = self.named(name, parse=False)
        if hit is not None:
            concept = hit[0]
            have = {concept.name, concept.heading.lower(), *(n.text for n in concept.names)}
            blank = any(v and not getattr(concept, k) for k, v in fields.items())
            if not blank and all(clean_name(n.text) in have for n in names):
                return hit
        made = self.ensure(hit[0].name if hit else name, names=names, **fields)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
        return made, hit[1] if hit else ""


class ReferencedLibrary[C: RefRow, R: AssetRow, D: DecisionRow](AssetLibrary[Any, Any, R, D]):
    """`AssetLibrary` over a concepts table of references: the same answers, with the words from `vocabulary`."""

    def __init__(
        self,
        concept: type[C],
        asset: type[R],
        decision: type[D],
        vocabulary: Vocabulary,
        *,
        noun: str = "asset",
        slot: Sequence[InstrumentedAttribute[Any]] = (),
        on_decision: Callable[[Session, R, D], None] | None = None,
    ) -> None:
        # No alias table: every use of one is overridden below.
        super().__init__(concept, type(None), asset, decision, noun=noun, slot=slot, on_decision=on_decision)
        self.vocabulary = vocabulary

    def of(self, row: C) -> Concept:
        """What an app's concept row is."""
        return self.vocabulary.get(row.ref)

    def rows(self, db: Session, concept: Concept) -> list[C]:
        """The app's rows for a concept, the one for its current id first."""
        c: type[C] = self.concept
        found = db.scalars(select(c).where(c.ref.in_(self.vocabulary.refs(concept))).order_by(c.id))
        return sorted(found, key=lambda row: row.ref != concept.id)

    def named(self, db: Session, name: str) -> tuple[C, str] | None:
        """None too for a thing the app has nothing of."""
        hit = self.vocabulary.named(name)
        if hit is None:
            return None
        rows = self.rows(db, hit[0])
        return (rows[0], hit[1]) if rows else None

    def nearest(self, db: Session, request: str, *, limit: int = 5) -> list[tuple[C, Near]]:
        """The things here nearest to `request` by words and meaning, best first, as strata-taxonomy ranks them. With
        the model down they are ranked by words alone; `Unavailable` when that finds none, or the service is down."""
        c: type[C] = self.concept
        rows: dict[int, C] = {}
        for row in db.scalars(select(c).order_by(c.id)):
            try:
                ref = self.of(row).id
            except KeyError:
                continue  # a row whose concept the service no longer has
            if ref not in rows or row.ref == ref:
                rows[ref] = row
        got = self.vocabulary.near(request, among=rows, limit=limit)
        if not got.meaning_available and not got.nearest:
            raise Unavailable("Matching by meaning is not available just now.")
        return [(rows[n.concept_id], n) for n in got.nearest if n.concept_id in rows]

    def held(self, db: Session, concept: Concept) -> C:
        """The app's row for a concept, added (not committed) if it has none."""
        rows = self.rows(db, concept)
        if rows:
            return rows[0]
        row = self.concept(ref=concept.id)
        db.add(row)
        db.flush()
        return row

    def hold(self, db: Session, name: str, **fields: Any) -> C:
        """The app's row for this name, asking strata-taxonomy to make the concept if it has none."""
        hit = self.vocabulary.named(name, parse=False)
        return self.held(db, hit[0] if hit else self.vocabulary.ensure(name, **fields))

    def name_of(self, concept: C) -> str:
        return self.of(concept).name

    def variants_of(self, concept: C) -> str:
        return self.of(concept).variants

    def same(self, db: Session, concept: C) -> list[int]:
        return [row.id for row in self.rows(db, self.of(concept))] or [concept.id]

    def matching(
        self, query: Select[*tuple[Any, ...]], q: str, *more: InstrumentedAttribute[str]
    ) -> Select[*tuple[Any, ...]]:
        c: type[C] = self.concept
        r = self.asset
        for word in clean_name(q).replace("-", " ").split():
            by_tags = self.vocabulary.starting(word)
            named = [
                and_(c.ref.in_(refs), r.tags == tags) if tags else c.ref.in_(refs) for tags, refs in by_tags.items()
            ]
            own = [starts_a_word(col, word) for col in (r.tags, *more)]
            query = query.where(or_(false(), *named, *own))
        return query
