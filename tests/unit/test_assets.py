"""strata_python.assets on real SQLite files and a real throwaway Postgres: which asset a name gets, what a search finds,
and what a person's decision does to an asset and the one it replaces."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import ForeignKey, MetaData, String, select
from sqlalchemy.orm import DeclarativeBase, Mapped, MappedAsDataclass, Session, mapped_column

from strata_python.assets.names import clean_name, parse_tags, parse_variants
from strata_python.assets.store import KEYWORD, AliasRow, AssetLibrary, AssetRow, ConceptRow, DecisionRow
from strata_python.db import NAMING_CONVENTION, guard, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine

PG = os.environ.get("STRATA_TEST_PG") == "1" or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
PG = PG or bool(os.environ.get(guard.TEST_ADMIN_URL))
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


class Base(MappedAsDataclass, DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Concept(ConceptRow, Base):
    __tablename__ = "concepts"


class Alias(AliasRow, Base):
    __tablename__ = "aliases"


class Picture(AssetRow, Base):
    __tablename__ = "pictures"
    look: Mapped[str] = mapped_column(String(20))


class Decision(DecisionRow, Base):
    __tablename__ = "decisions"
    asset_id: Mapped[int] = mapped_column(ForeignKey("pictures.id", ondelete="CASCADE"), index=True)
    reason: Mapped[str] = mapped_column(String(20), default="")  # an app's own column


TOLD: list[tuple[int, int, str]] = []


def _tell(_: Session, p: Picture, d: Decision) -> None:
    TOLD.append((p.id, d.id, d.status))


LIB = AssetLibrary(
    Concept, Alias, Picture, Decision, noun="picture", slot=(Picture.look, Picture.tags), on_decision=_tell
)


@pytest.fixture(params=BACKENDS)
def db(request: pytest.FixtureRequest) -> Iterator[Session]:
    TOLD.clear()
    with scratch_database(request.param == "postgres") as url:
        eng = scratch_engine(url)
        Base.metadata.create_all(eng)
        try:
            with Session(eng) as s:
                yield s
        finally:
            eng.dispose()


def concept(db: Session, name: str, *names: str, keywords: str = "", **more: str) -> int:
    c = Concept(name=name, **more)
    db.add(c)
    db.flush()
    db.add_all(Alias(concept_id=c.id, text=n, source="taxonomy") for n in names)
    db.add_all(Alias(concept_id=c.id, text=k, source=KEYWORD) for k in keywords.split())
    db.commit()
    return c.id


def picture(db: Session, concept_id: int, tags: str = "", *, look: str = "own", status: str = "approved") -> int:
    p = Picture(concept_id=concept_id, tags=tags, look=look, status=status)
    db.add(p)
    db.commit()
    return p.id


def ids(db: Session, q: str) -> list[int]:
    query = LIB.matching(select(Picture, Concept).join(Concept, Concept.id == Picture.concept_id), q, Picture.look)
    return LIB.page(db, query, make=lambda row: row[0].id).items


def test_names_tags_and_variants_are_written_one_way():
    assert clean_name("  Fire \n Engine ") == "fire engine"
    assert parse_tags(["Sliced", "side view", "sliced", " "]) == "side-view sliced"
    assert parse_variants("cut: whole sliced; view: side-view front-view;") == {
        "cut": ["whole", "sliced"],
        "view": ["side-view", "front-view"],
    }
    with pytest.raises(ValueError, match="letters, digits and hyphens"):
        parse_tags(["50%"])
    with pytest.raises(ValueError, match="at most 12 tags; this is 13"):
        parse_tags(str(n) for n in range(13))


@pytest.mark.parametrize("bad", ["cut: whole", "cut whole sliced", "cut: whole whole", "a: b c; a: d e", "A: b c"])
def test_variants_that_say_nothing_are_refused(bad: str):
    with pytest.raises(ValueError, match="two or more values"):
        parse_variants(bad)


def test_a_name_is_a_heading_then_a_name_then_a_plural_then_another_name(db: Session):
    other = concept(db, "one", "bat")
    plural = concept(db, "two", plural="bat")
    name = concept(db, "bat")
    heading = concept(db, "four", heading="Bat")
    for expected in (heading, name, plural, other):
        found = LIB.named(db, " BAT ")
        assert found is not None
        assert found[0].id == expected
        db.delete(found[0])
        db.commit()
    assert LIB.named(db, "bat") is None
    assert LIB.named(db, " ") is None


def test_a_search_word_finds_a_concept_and_never_answers_for_it(db: Session):
    tram = picture(db, concept(db, "aerial tramway", keywords="car"))
    with pytest.raises(KeyError, match="no picture of 'car'"):
        LIB.find(db, "Car")
    assert ids(db, "car") == [tram]


def test_a_plain_request_gets_the_first_variant(db: Session):
    ham = concept(db, "ham", variants="cut: whole sliced")
    sliced = picture(db, ham, "sliced")
    assert LIB.find(db, "ham").id == sliced  # better that than nothing
    plain = picture(db, ham)
    assert LIB.find(db, "ham").id == plain
    whole = picture(db, ham, "whole")
    assert LIB.find(db, "ham").id == whole
    assert LIB.find(db, "ham", ["Sliced"]).id == sliced
    with pytest.raises(KeyError, match="no approved picture of 'ham' tagged raw"):
        LIB.find(db, "ham", ["raw"])


def test_the_asked_for_then_the_preferred_then_the_simplest(db: Session):
    cat = concept(db, "cat")
    tagged = picture(db, cat, "side-view")
    plain = picture(db, cat, look="noto")
    plain_own = picture(db, cat)
    assert LIB.find(db, "cat").id == plain_own  # the newest of equals
    assert LIB.find(db, "cat", then=lambda p: p.look == "noto").id == plain
    LIB.prefer(db, tagged)
    assert LIB.find(db, "cat").id == tagged
    assert LIB.find(db, "cat", first=lambda p: p.look == "noto").id == plain
    LIB.prefer(db, plain)
    assert [p.id for p in db.scalars(select(Picture).where(Picture.preferred))] == [plain]


def test_another_name_can_stand_for_tags(db: Session):
    bed = concept(db, "bed")
    db.add(Alias(concept_id=bed, text="double bed", source="taxonomy", tags="double"))
    db.commit()
    single = picture(db, bed)
    assert LIB.find(db, "double bed").id == single  # none is approved, so the bed there is
    double = picture(db, bed, "double")
    assert LIB.find(db, "double bed").id == double
    assert ids(db, "double bed") == [double]
    assert ids(db, "bed") == [single, double]


def test_a_search_wants_every_word_to_start_a_word(db: Session):
    face = picture(db, concept(db, "cat face", category="animals-nature"), "side-view")
    picture(db, concept(db, "book", tags="education"), look="noto")
    assert ids(db, "cat") == [face]
    assert ids(db, "nature cat view own") == [face]
    assert ids(db, "animals-nature") == [face]
    assert ids(db, "cat noto") == []
    assert ids(db, "%") == []  # a wildcard is a character
    assert len(ids(db, "")) == 2


def test_another_name_that_is_also_the_plural_keeps_its_tags(db: Session):
    paw = concept(db, "paw print", plural="paw prints")
    db.add(Alias(concept_id=paw, text="paw prints", source="merged", tags="pair"))
    one, pair = picture(db, paw), picture(db, paw, "pair")
    assert (LIB.find(db, "paw print").id, LIB.find(db, "paw prints").id) == (one, pair)


def test_pages_follow_the_last_one_held_and_counts_leave_out_nothing_named(db: Session):
    cat = concept(db, "cat", category="animals")
    held = [picture(db, cat, look=look) for look in ("a", "b", "c")]
    picture(db, concept(db, "thing"), status="candidate")
    query = select(Picture).where(Picture.status == "approved")
    one = LIB.page(db, query, make=lambda row: row[0].id, limit=2)
    assert (one.items, one.next) == (held[:2], str(held[1]))
    two = LIB.page(db, query, make=lambda row: row[0].id, limit=2, after=held[1])
    assert (two.items, two.next) == (held[2:], None)
    assert [(c.name, c.count) for c in LIB.counts(db, Concept.category)] == [("animals", 3)]
    assert [(c.name, c.count) for c in LIB.counts(db, Picture.look, Picture.look != "own")] == [
        ("a", 1),
        ("b", 1),
        ("c", 1),
    ]


def test_approving_takes_the_place_of_the_one_in_its_slot(db: Session):
    cat = concept(db, "cat")
    old, elsewhere = picture(db, cat), picture(db, cat, look="noto")
    LIB.prefer(db, old)
    new = picture(db, cat, status="candidate")
    assert LIB.approve(db, new, "clearer").preferred
    state = {p.id: (p.status, p.preferred) for p in db.scalars(select(Picture))}
    assert state == {old: ("superseded", False), elsewhere: ("approved", False), new: ("approved", True)}
    assert [(d.status, d.note) for d in LIB.decisions(db, old)] == [("superseded", f"Superseded by picture {new}.")]
    assert [(d.status, d.note, d.actor) for d in LIB.decisions(db, new)] == [("approved", "clearer", "operator")]
    assert [(p, status) for p, _, status in TOLD] == [(old, "superseded"), (new, "approved")]
    LIB.approve(db, new)
    assert len(LIB.decisions(db, new)) == 1  # nothing was decided
    assert LIB.approve(db, old).status == "approved"  # and the old one can come back
    assert LIB.decisions(db, new)[-1].status == "superseded"


def test_a_library_with_no_slot_keeps_every_approved_one(db: Session):
    many = AssetLibrary(Concept, Alias, Picture, Decision)
    cat = concept(db, "cat")
    picture(db, cat)
    many.approve(db, picture(db, cat, status="candidate"))
    assert {p.status for p in db.scalars(select(Picture))} == {"approved"}


def test_only_a_waiting_one_is_rejected_and_reopening_makes_it_wait(db: Session):
    p = picture(db, concept(db, "cat"))
    LIB.prefer(db, p)
    with pytest.raises(ValueError, match="Only a waiting picture can be rejected; this one is approved"):
        LIB.reject(db, p)
    db.rollback()
    assert not LIB.reopen(db, p).preferred
    LIB.reopen(db, p)
    row = LIB.reject(db, p, "tail is detached", "reviewer", reason="broken")
    assert db.scalars(select(Decision.reason).order_by(Decision.id)).all()[-1] == "broken"
    assert row.decided is not None
    with pytest.raises(ValueError, match="this one is rejected"):
        LIB.approve(db, p)
    with pytest.raises(ValueError, match="Only an approved picture can be preferred"):
        LIB.prefer(db, p)
    db.rollback()
    told = [(d.status, d.actor) for d in LIB.decisions(db, p)]
    assert told == [("candidate", "operator"), ("rejected", "reviewer")]
    assert LIB.decisions(db, p)[0].created.utcoffset() is not None


def test_a_decision_that_cannot_be_kept_changes_nothing(db: Session):
    p = picture(db, concept(db, "cat"), status="candidate")
    for note, actor, said in (
        ("x" * 501, "me", "500 characters"),
        ("a\x00", "me", "of text"),
        ("", " ", "who decided"),
    ):
        with pytest.raises(ValueError, match=said):
            LIB.approve(db, p, note, actor)
        db.rollback()
    assert db.get_one(Picture, p).status == "candidate"
    with pytest.raises(KeyError, match="There is no picture 99"):
        LIB.approve(db, 99)
