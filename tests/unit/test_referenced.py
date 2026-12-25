"""strata_python.assets.referenced: the same library with its words read from strata-taxonomy, over SQLite."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

import pytest
from sqlalchemy import ForeignKey, MetaData, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, MappedAsDataclass, Session, mapped_column

from strata_python.assets.referenced import ReferencedLibrary, RefRow, Vocabulary
from strata_python.assets.store import AssetRow, DecisionRow
from strata_python.clients.taxonomy import (
    Concept,
    ConceptBook,
    ConceptName,
    Ensured,
    Near,
    TaxonomyClient,
    Unavailable,
)
from strata_python.clients.taxonomy_memory import MemoryTaxonomy
from strata_python.db import NAMING_CONVENTION


class Base(MappedAsDataclass, DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Row(RefRow, Base):
    __tablename__ = "concepts"


class Picture(AssetRow, Base):
    __tablename__ = "pictures"


class Decision(DecisionRow, Base):
    __tablename__ = "decisions"
    asset_id: Mapped[int] = mapped_column(ForeignKey("pictures.id", ondelete="CASCADE"), index=True)


class Service(TaxonomyClient):
    """strata-taxonomy as the client shows it; the HTTP shapes are `test_taxonomy_client`'s."""

    def __init__(self, *concepts: Concept) -> None:
        super().__init__()
        self.held, self.number, self.down, self.reads = list(concepts), 1, False, 0

    def concepts_version(self) -> int:
        if self.down:
            raise Unavailable("down")
        return self.number

    def concepts(self) -> ConceptBook:
        self.concepts_version()
        self.reads += 1
        return ConceptBook(self.number, tuple(self.held))

    def ensure_concept(self, name: str, **kw: Any) -> Ensured:
        made = Concept(id=99, name=name, category=kw.get("category", ""))
        self.held.append(made)
        self.number += 1
        return Ensured(made, "", True)


CAT = Concept(
    id=1,
    name="cat",
    plural="cats",
    category="animal",
    variants="view: side-view front-view",
    names=(ConceptName("moggy"), ConceptName("cat face", "face", "catalogue"), ConceptName("whiskers", "", "keyword")),
    merged={2: "kitten"},
)
BED = Concept(id=3, name="bed", heading="bed (furniture)")


@pytest.fixture
def db() -> Iterator[Session]:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


def _library(service: TaxonomyClient, **kw: Any) -> ReferencedLibrary[Row, Picture, Decision]:
    return ReferencedLibrary(Row, Picture, Decision, Vocabulary(service, **kw), noun="picture")


def _add(db: Session, ref: int, tags: str = "") -> Picture:
    row = db.scalar(select(Row).where(Row.ref == ref)) or Row(ref=ref)
    db.add(row)
    db.flush()
    p = Picture(concept_id=row.id, tags=tags, status="approved")
    db.add(p)
    db.flush()
    return p


def test_a_name_finds_the_asset_whatever_id_it_was_filed_under(db: Session):
    library = _library(Service(CAT, BED))
    side, face, kitten = _add(db, 1, "side-view"), _add(db, 1, "face"), _add(db, 2, "kitten")
    assert library.find(db, "Cats").id == side.id
    assert library.find(db, "moggy").id == side.id
    assert library.find(db, "cat face").id == face.id
    assert library.find(db, "cat", ["kitten"]).id == kitten.id
    for unknown in ("whiskers", "unicorn", "bed"):  # a search word, nothing, and a thing with no asset
        with pytest.raises(KeyError, match="no picture"):
            library.find(db, unknown)
    with pytest.raises(KeyError, match="no approved picture of 'cat'"):
        library.find(db, "cat", ["sliced"])


def test_search_reads_names_tags_and_categories(db: Session):
    library = _library(Service(CAT, BED))
    a, b, c = _add(db, 1, "side-view"), _add(db, 1, "face"), _add(db, 3)

    def found(q: str) -> list[int]:
        query = select(Picture, Row).join(Row, Row.id == Picture.concept_id).order_by(Picture.id)
        return [p.id for p in db.scalars(library.matching(query, q))]

    assert found("anim") == [a.id, b.id]
    assert found("whisk") == [a.id, b.id]
    assert found("cat face") == [b.id]
    assert found("side") == [a.id]
    assert found("bed") == [c.id]
    assert found("zebra") == []


def test_a_new_thing_is_made_there_and_kept_here_by_reference(db: Session):
    service = Service(CAT)
    library = _library(service)
    assert library.hold(db, "cats").ref == 1
    row = library.hold(db, "flag of wales", category="flag")
    assert (row.ref, library.name_of(row), library.of(row).category) == (99, "flag of wales", "flag")
    assert library.hold(db, "flag of wales").id == row.id
    with pytest.raises(KeyError):
        library.vocabulary.get(1234)


def test_what_is_filed_under_a_merged_id_is_held_and_preferred_with_the_rest(db: Session):
    library = _library(Service(CAT))
    old = _add(db, 2, "kitten")
    assert library.hold(db, "cat").id == old.concept_id  # not a second row for the same thing
    new = _add(db, 1, "kitten")
    old.preferred = True
    db.flush()
    library.prefer(db, new.id)
    assert (old.preferred, new.preferred) == (False, True)


def test_one_thread_reads_again_while_the_others_use_the_copy():
    service, now = Service(CAT), [0.0]
    words = Vocabulary(service, every=10, clock=lambda: now[0])
    words.all()
    now[0], service.number = 11, 2
    with words._lock:  # pyright: ignore[reportPrivateUsage]  # another thread is asking
        assert words.named("cat") is not None
    assert service.reads == 1


def test_only_what_is_missing_is_told():
    service = Service(CAT)
    words = Vocabulary(service)
    assert words.tell("moggy", category="animal") == (CAT, "")
    assert not service.held[1:]  # nothing to tell
    made, _ = words.tell("dog", category="animal")
    assert words.named("dog") == (made, "")
    assert service.reads == 1


def test_the_copy_in_memory_answers_while_the_service_is_down():
    service, now = Service(CAT), [0.0]
    words = Vocabulary(service, every=10, clock=lambda: now[0])
    assert words.get(2).name == "cat"
    service.number, service.held = 2, [BED]
    assert words.named("cat") is not None  # not asked again yet
    now[0], service.down = 11, True
    assert words.named("cat") is not None
    now[0], service.down = 22, False
    assert words.named("cat") is None
    assert service.reads == 2
    service.down = True
    with pytest.raises(Unavailable):
        Vocabulary(service).all()


def test_the_client_reads_a_concept():
    d = json.loads(json.dumps(asdict(CAT)))
    assert Concept.from_json(d) == CAT


def test_the_memory_service_makes_adds_and_merges_over_http():
    memory = MemoryTaxonomy(CAT)
    with memory.serve() as url:
        client = TaxonomyClient(url)
        words = Vocabulary(client, every=0)
        made = words.ensure("Flag of Wales", names=[ConceptName("welsh flag")], category="flag", kind="illustration")
        assert (made.name, made.category, [n.text for n in made.names]) == ("flag of wales", "flag", ["welsh flag"])
        assert client.ensure_concept("moggy").concept.id == CAT.id
        assert client.ensure_concept("moggy", strict=True).created
        client.add_concept_name(made.id, ConceptName("draig"))
        assert client.change_concept(made.id, description="Red on green.").description == "Red on green."
        other = client.ensure_concept("ddraig").concept
        merged = client.merge_concepts(made.id, other.id, ["red"])
        assert merged.merged == {other.id: "red"}
        assert words.named("ddraig") == (words.get(made.id), "red")
    memory.down = True
    with pytest.raises(Unavailable):
        memory.concepts()


def test_a_phrase_is_read_by_the_service_once_and_not_when_filing() -> None:
    words = MemoryTaxonomy(Concept(1, "apple", variants="cut: whole sliced"))
    words.phrases["sliced apple"] = (1, "sliced")
    vocabulary = Vocabulary(words, every=3600)
    found = vocabulary.named("Sliced  apple")
    assert found
    assert (found[0].id, found[1]) == (1, "sliced")
    words.down = True  # read before, so answered without asking
    assert vocabulary.named("sliced apple")
    assert vocabulary.named("apple")
    assert vocabulary.named("baked apple") is None  # not read, and the service is away
    assert vocabulary.named("sliced apple", parse=False) is None
    words.down = False
    words.phrases["baked apple"] = (1, "baked")
    assert vocabulary.named("baked apple")  # a failed reading is not remembered


def test_nearest_is_among_what_the_app_has(db: Session) -> None:
    words = MemoryTaxonomy(Concept(1, "cat"), Concept(2, "dog"), Concept(3, "fox"))
    words.nearby = [Near(3, "fox", 0.1, True), Near(2, "dog", 0.2, True)]
    library = _library(words)
    library.hold(db, "dog")
    assert [(library.name_of(row), n.distance) for row, n in library.nearest(db, "hound")] == [("dog", 0.2)]
    words.meaning_down = True
    with pytest.raises(Unavailable):
        library.nearest(db, "hound")
