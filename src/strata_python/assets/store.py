"""A library of assets found by name, searched, and approved by a person. Needs the db extra (`strata-python[db]`).

    # models.py: the shared columns, plus whatever is the app's own
    class Concept(ConceptRow, Base):
        __tablename__ = "concepts"

    class Alias(AliasRow, Base):
        __tablename__ = "aliases"

    class Model(AssetRow, Base):
        __tablename__ = "models"
        __table_args__ = ({"sqlite_autoincrement": True},)          # an id never comes to mean another file
        triangles: Mapped[int]

    class Decision(DecisionRow, Base):
        __tablename__ = "decisions"
        asset_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)

    # library.py
    MODELS = AssetLibrary(Concept, Alias, Model, Decision, noun="model")
    MODELS.find(db, "motor car")                                    # the approved model that name is answered with
    MODELS.page(db, MODELS.matching(select(Model, Concept), "red car"), make=summary, after=after, limit=40)
    MODELS.approve(db, 7)

Why it is here: strata-etch (pictures) and strata-threedee (3D models) are the same library over different files, and had
begun to answer the same word differently. What differs stays in the app: the files, how they are made, the collection
they belong to (a look, a pack) and what a list shows.

The rules, which are Etch's:
- A concept is found by its heading, name, plural or another name of it. A `keyword` is a search word that goes with the
  concept ("car" with aerial tramway): it finds the concept in a search and never answers for it.
- A way assets of one concept differ is a tag on the asset. A plain request gets the concept's first variant
  (`cut: whole sliced`), then an untagged asset; asking for a tag never gets an asset without it.
- An asset's content never changes. Its `status` does, and each change by a person is a decision row, written with it.
- Approving an asset supersedes the approved one in its slot (`slot`, the app's columns: for Etch the look and the tags)."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

from sqlalchemy import (
    Boolean,
    ColumnElement,
    DateTime,
    ForeignKey,
    Integer,
    Select,
    String,
    Text,
    and_,
    case,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.orm import InstrumentedAttribute, Mapped, MappedAsDataclass, Session, mapped_column

from strata_python.assets.names import clean_name, parse_tags, parse_variants
from strata_python.contracts import ApiModel, Page
from strata_python.db.writes import lock_row

Status = Literal["candidate", "approved", "rejected", "superseded"]
STATUSES: tuple[Status, ...] = ("candidate", "approved", "rejected", "superseded")
KEYWORD = "keyword"
NOT_NAMES = (KEYWORD, "merged-word")  # alias sources that are search words; `merged-word` is one a merge carried over
NOTE_LIMIT, ACTOR_LIMIT = 500, 80


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def as_utc(t: datetime.datetime) -> datetime.datetime:
    """A stored time in UTC: SQLite keeps no zone, so its times come back naive; Postgres's in the session's zone."""
    return t.replace(tzinfo=datetime.UTC) if t.tzinfo is None else t.astimezone(datetime.UTC)


class ConceptRow(MappedAsDataclass, kw_only=True):
    """What an asset shows. `name` is what is asked for ("cat"); `heading` the taxonomy's word where a name has two
    senses ("bat (animal)"); `tags` its search words; `variants` the ways its assets should differ (`parse_variants`)."""

    id: Mapped[int] = mapped_column(Integer, primary_key=True, init=False)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    heading: Mapped[str] = mapped_column(String(160), default="", server_default="")
    plural: Mapped[str] = mapped_column(String(120), default="", server_default="")
    category: Mapped[str] = mapped_column(String(60), default="", server_default="", index=True)
    tags: Mapped[str] = mapped_column(Text, default="", server_default="")
    variants: Mapped[str] = mapped_column(String(400), default="", server_default="")


class AliasRow(MappedAsDataclass, kw_only=True):
    """Another word for a concept. `source` says who gave it, and whether it is a name (`NOT_NAMES`). `tags` are the
    assets it means: "double bed" is bed, tagged double."""

    id: Mapped[int] = mapped_column(Integer, primary_key=True, init=False)
    concept_id: Mapped[int] = mapped_column(ForeignKey("concepts.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(String(120), index=True)
    source: Mapped[str] = mapped_column(String(20))
    tags: Mapped[str] = mapped_column(String(400), default="", server_default="")


class AssetRow(MappedAsDataclass, kw_only=True):
    """One asset of a concept; the app adds its content, which never changes. `source_ref` is where it came from in its
    collection; `decided` is when a person last changed its status."""

    id: Mapped[int] = mapped_column(Integer, primary_key=True, init=False)
    concept_id: Mapped[int] = mapped_column(ForeignKey("concepts.id"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="candidate", server_default="candidate", index=True)
    tags: Mapped[str] = mapped_column(String(400), default="", server_default="")
    preferred: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    source_ref: Mapped[str] = mapped_column(String(200), default="", server_default="")
    created: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default_factory=_now)
    decided: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True), default=None)


class DecisionRow(MappedAsDataclass, kw_only=True):
    """What was decided about an asset, never rewritten. The app declares `asset_id` again with its foreign key."""

    id: Mapped[int] = mapped_column(Integer, primary_key=True, init=False)
    asset_id: Mapped[int] = mapped_column(Integer, index=True)
    status: Mapped[str] = mapped_column(String(20))
    note: Mapped[str] = mapped_column(String(NOTE_LIMIT), default="", server_default="")
    actor: Mapped[str] = mapped_column(String(ACTOR_LIMIT), default="operator", server_default="operator")
    created: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default_factory=_now)


class Count(ApiModel):
    """How many assets one value of a filter holds."""

    name: str
    count: int


class DecisionOut(ApiModel):
    """One decision. `actor` is the label recorded, never a claim about who a person is."""

    status: Status
    note: str
    actor: str
    created: datetime.datetime


C = TypeVar("C", bound=ConceptRow)
A = TypeVar("A", bound=AliasRow)
R = TypeVar("R", bound=AssetRow)
D = TypeVar("D", bound=DecisionRow)
T = TypeVar("T")


class AssetLibrary[C: ConceptRow, A: AliasRow, R: AssetRow, D: DecisionRow]:
    """The library over an app's four tables. Functions take the caller's `Session`; those that decide something commit.
    `noun` is what a message calls an asset. `slot` are the asset columns within which only one asset of a concept is
    approved. `on_decision` runs in the decision's own transaction, for an app that tells somebody about it."""

    def __init__(
        self,
        concept: type[C],
        alias: type[A],
        asset: type[R],
        decision: type[D],
        *,
        noun: str = "asset",
        slot: Sequence[InstrumentedAttribute[Any]] = (),
        on_decision: Callable[[Session, R, D], None] | None = None,
    ) -> None:
        self.concept, self.alias, self.asset, self.decision = concept, alias, asset, decision
        self.noun, self.slot, self.on_decision = noun, tuple(slot), on_decision

    # By name

    def named(self, db: Session, name: str) -> tuple[C, str] | None:
        """The concept a name means and the tags the name stands for ("double bed": bed, `double`). A heading wins over a
        name, a name over a plural and a plural over another name; the older concept wins a tie."""
        key = clean_name(name)
        if not key:
            return None
        c, a = self.concept, self.alias
        own = [func.lower(col) == key for col in (c.heading, c.name, c.plural)]
        called = and_(func.lower(a.text) == key, a.source.not_in(NOT_NAMES))
        place = case(*((is_it, n) for n, is_it in enumerate(own)), else_=len(own))
        found = or_(*own, c.id.in_(select(a.concept_id).where(called)))
        concept = db.scalar(select(c).where(found).order_by(place, c.id).limit(1))
        if concept is None:
            return None
        if key in (concept.heading.lower(), concept.name.lower()):
            return concept, ""
        # Not the plural: "paw prints", merged into paw print, still means the picture of a pair.
        return concept, db.scalar(select(a.tags).where(a.concept_id == concept.id, called).limit(1)) or ""

    def best(
        self,
        db: Session,
        concept: C,
        tags: str = "",
        *,
        first: Callable[[R], bool] = lambda _: True,
        then: Callable[[R], bool] = lambda _: True,
    ) -> R | None:
        """The approved asset a request for the concept gets, of those with every one of `tags`: one the caller asked for
        (`first`: a look), else the preferred one, else the first variant, else one that is no variant, else one that
        suits the app (`then`: its default look), else one with no other tags, else the newest."""
        r = self.asset
        mine = r.concept_id.in_(self.same(db, concept))
        rows = db.scalars(select(r).where(mine, r.status == "approved").order_by(r.id))
        wanted = set(tags.split())
        facets = parse_variants(self.variants_of(concept)).values()
        plain, lesser = {v[0] for v in facets} - wanted, {value for v in facets for value in v[1:]} - wanted

        def rank(row: R) -> tuple[bool, bool, bool, bool, bool, bool, int]:
            has = set(row.tags.split())
            return (
                not first(row),
                not row.preferred,
                bool(has & lesser),
                bool(plain) and not has & plain,
                not then(row),
                bool(has - plain - wanted),
                -row.id,  # a newer one of an equal standing was made to better the older
            )

        return min((row for row in rows if wanted <= set(row.tags.split())), key=rank, default=None)

    def find(
        self,
        db: Session,
        name: str,
        tags: Sequence[str] = (),
        *,
        first: Callable[[R], bool] = lambda _: True,
        then: Callable[[R], bool] = lambda _: True,
    ) -> R:
        """The approved asset a name is answered with. A name that stands for tags tries those first, then the concept's
        own answer. KeyError (a 404) when there is none, so the caller can use something else."""
        wanted, found = parse_tags(tags), self.named(db, name)
        if found is None:
            raise KeyError(f"There is no {self.noun} of {clean_name(name)!r}.")
        concept, meant = found
        row = self.best(db, concept, f"{wanted} {meant}", first=first, then=then) if meant else None
        row = row or self.best(db, concept, wanted, first=first, then=then)
        if row is None:
            tagged = f" tagged {wanted}" if wanted else ""
            raise KeyError(f"There is no approved {self.noun} of {self.name_of(concept)!r}{tagged}.")
        return row

    # What a concept is. An app whose words are kept elsewhere answers these from there (`referenced`).

    def name_of(self, concept: C) -> str:
        return concept.name

    def variants_of(self, concept: C) -> str:
        return concept.variants

    def same(self, db: Session, concept: C) -> list[int]:
        """The rows of the app's concepts table that are this one thing."""
        return [concept.id]

    # Search

    def matching(
        self, query: Select[*tuple[Any, ...]], q: str, *more: InstrumentedAttribute[str]
    ) -> Select[*tuple[Any, ...]]:
        """`query`, which selects from the asset and its concept, kept to assets where every word of `q` starts a word of
        the concept, one of its other names, the asset's tags or a column in `more`. The start only: "cat" finds "cat
        face" and not "education". A name that stands for tags finds only the assets that have exactly those."""
        c, a, r = self.concept, self.alias, self.asset
        for word in clean_name(q).replace("-", " ").split():
            named = select(a.id).where(
                a.concept_id == c.id, or_(a.tags == "", a.tags == r.tags), starts_a_word(a.text, word)
            )
            columns = (c.name, c.heading, c.plural, c.category, c.tags, r.tags, *more)
            query = query.where(or_(*(starts_a_word(col, word) for col in columns), named.exists()))
        return query

    def page(
        self,
        db: Session,
        query: Select[*tuple[Any, ...]],
        *,
        make: Callable[[Any], T],
        after: int | None = None,
        limit: int = 40,
    ) -> Page[T]:
        """One page in the order assets were added. `after` is the last id the caller holds, so a decision between two
        pages cannot make one skip. `query` must select the asset first."""
        r = self.asset
        if after is not None:
            query = query.where(r.id > after)
        rows = db.execute(query.order_by(None).order_by(r.id).limit(limit + 1)).all()
        more = len(rows) > limit
        return Page(items=[make(row) for row in rows[:limit]], next=str(rows[limit - 1][0].id) if more else None)

    def counts(self, db: Session, column: InstrumentedAttribute[str], *where: ColumnElement[bool]) -> list[Count]:
        """How many assets each value of an asset's or concept's column holds, by name; an empty value is left out."""
        c, r = self.concept, self.asset
        query = (
            select(column, func.count(r.id)).select_from(r).join(c, c.id == r.concept_id).where(column != "", *where)
        )
        return [Count(name=str(name), count=n) for name, n in db.execute(query.group_by(column).order_by(column))]

    # Review

    def locked(self, db: Session, asset_id: int) -> tuple[R, C]:
        """The asset and its concept, locked until the transaction ends and read after the locks. Always the concept
        first, so that approving one asset of a concept while another is unapproved cannot deadlock. SQLite's lock is the
        whole database's and must be the transaction's first statement, or it may hold an older snapshot."""
        c, r = self.concept, self.asset
        try:
            if db.get_bind().dialect.name != "sqlite":
                of = select(c.id).join(r, r.concept_id == c.id).where(r.id == asset_id)
                concept_id = db.scalar(of)
                if concept_id is not None:
                    lock_row(db, c, concept_id)
            asset = lock_row(db, r, asset_id)
            return asset, lock_row(db, c, asset.concept_id)
        except KeyError:
            raise KeyError(f"There is no {self.noun} {asset_id}.") from None

    def record(self, db: Session, asset: R, status: Status, note: str = "", actor: str = "operator", **more: Any) -> D:
        """Change an asset's status and write the decision with it, in the caller's transaction. `more` are the app's own
        columns of a decision (Etch's quick reason)."""
        note, actor = note.strip(), actor.strip()
        if "\x00" in note or len(note) > NOTE_LIMIT:
            raise ValueError(f"Keep a note to {NOTE_LIMIT} characters of text.")
        if not actor or len(actor) > ACTOR_LIMIT:
            raise ValueError(f"Say who decided, in 1 to {ACTOR_LIMIT} characters.")
        row = self.decision(asset_id=asset.id, status=status, note=note, actor=actor, **more)
        asset.status, asset.decided = status, row.created
        if status != "approved":
            asset.preferred = False
        db.add(row)
        if self.on_decision is not None:
            db.flush()  # the app's row about this decision needs its id
            self.on_decision(db, asset, row)
        return row

    def approve(self, db: Session, asset_id: int, note: str = "", actor: str = "operator") -> R:
        """Approve a waiting asset, or bring a superseded one back. The approved one in its slot is superseded and hands
        on being preferred. Approving an approved asset changes nothing."""
        asset, concept = self.locked(db, asset_id)
        if asset.status not in ("candidate", "superseded", "approved"):
            raise ValueError(f"Only a waiting or superseded {self.noun} can be approved; this one is {asset.status}.")
        if asset.status != "approved":
            self.supersede(db, asset, concept, actor)
            self.record(db, asset, "approved", note, actor)
        db.commit()
        return asset

    def supersede(self, db: Session, asset: R, concept: C, actor: str = "operator") -> list[R]:
        """Supersede the approved assets in this asset's slot, in the caller's transaction, which holds the locks."""
        if not self.slot:
            return []
        r = self.asset
        same = [col == getattr(asset, col.key) for col in self.slot]
        mine = r.concept_id.in_(self.same(db, concept))
        held = select(r).where(mine, r.status == "approved", r.id != asset.id, *same)
        olds = list(db.scalars(held))
        for old in olds:
            asset.preferred = asset.preferred or old.preferred
            self.record(db, old, "superseded", f"Superseded by {self.noun} {asset.id}.", actor)
        return olds

    def reject(self, db: Session, asset_id: int, note: str = "", actor: str = "operator", **more: Any) -> R:
        """Turn down a waiting asset. An approved one is reopened first, so taking it out of use is its own decision."""
        asset, _ = self.locked(db, asset_id)
        if asset.status != "candidate":
            raise ValueError(f"Only a waiting {self.noun} can be rejected; this one is {asset.status}.")
        self.record(db, asset, "rejected", note, actor, **more)
        db.commit()
        return asset

    def reopen(self, db: Session, asset_id: int, note: str = "", actor: str = "operator") -> R:
        """Put a decided asset back to waiting. One that is waiting already is left as it is."""
        asset, _ = self.locked(db, asset_id)
        if asset.status != "candidate":
            self.record(db, asset, "candidate", note, actor)
        db.commit()
        return asset

    def prefer(self, db: Session, asset_id: int) -> R:
        """Make an approved asset the one its concept is answered with, in place of any other."""
        asset, concept = self.locked(db, asset_id)
        if asset.status != "approved":
            raise ValueError(f"Only an approved {self.noun} can be preferred; this one is {asset.status}.")
        r = self.asset
        mine = r.concept_id.in_(self.same(db, concept))
        db.execute(update(r).where(mine, r.id != asset.id).values(preferred=False))
        asset.preferred = True
        db.commit()
        return asset

    def decisions(self, db: Session, asset_id: int) -> list[DecisionOut]:
        """Every decision about an asset, oldest first."""
        d = self.decision
        return [
            DecisionOut.model_validate(
                {"status": x.status, "note": x.note, "actor": x.actor, "created": as_utc(x.created)}
            )
            for x in db.scalars(select(d).where(d.asset_id == asset_id).order_by(d.id))
        ]


def starts_a_word(column: InstrumentedAttribute[str], word: str) -> ColumnElement[bool]:
    # A hyphen counts as a space, so "nature" starts a word of "animals-nature".
    words = func.replace(func.lower(column), "-", " ")
    return or_(words.startswith(word, autoescape=True), words.contains(f" {word}", autoescape=True))
