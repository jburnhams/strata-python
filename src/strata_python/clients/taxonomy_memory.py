"""strata-taxonomy's concepts, world model, colours, materials and lists in memory, for an app's tests. Standard library only.

    words = MemoryTaxonomy(Concept(1, "cat", names=(ConceptName("moggy"),)))
    library.vocabulary.client = words            # in the test's process
    with words.serve() as url:                   # or over HTTP, for a command run as a subprocess (STRATA_TAXONOMY_URL)

Implements every public `TaxonomyClient` method so tests run hermetically and `assert_test_double_matches_client`
passes with zero drift."""

from __future__ import annotations

import contextlib
import copy
import json
import threading
import urllib.parse
from collections.abc import Collection, Generator, Mapping, Sequence
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from strata_python.client import Json
from strata_python.clients.taxonomy import (
    ColourEntry,
    CategoryBook,
    CategoryNode,
    Colouring,
    Concept,
    ConceptBook,
    ConceptName,
    Ensured,
    Found,
    GameWorldSummary,
    ListSummary,
    Material,
    MeaningDetail,
    Near,
    PartFact,
    PartInput,
    Place,
    PlausibleMaterials,
    Pronunciation,
    Rejected,
    Route,
    TaxonomyClient,
    ThingContents,
    Unavailable,
    Understood,
    Whereabouts,
    WordLinks,
    WordList,
    WordPage,
    WordRecord,
    WorldFacts,
    WorldGap,
    WorldGapsReport,
    name_table,
)

_FILLED = ("heading", "plural", "category", "subject_group", "meaning", "description", "variants")

DEFAULT_COLOURS: tuple[ColourEntry, ...] = (
    ColourEntry("red", "#d32f2f"),
    ColourEntry("orange", "#f57c00"),
    ColourEntry("yellow", "#fbc02d"),
    ColourEntry("green", "#388e3c"),
    ColourEntry("blue", "#1565c0"),
    ColourEntry("purple", "#7b1fa2"),
    ColourEntry("pink", "#f06292"),
    ColourEntry("brown", "#6d4c41"),
    ColourEntry("black", "#212121"),
    ColourEntry("white", "#fafafa"),
    ColourEntry("grey", "#9e9e9e", ("gray",)),
    ColourEntry("silver", "#b8bec6", (), False),
    ColourEntry("gold", "#f2bc1a", (), False),
)


class MemoryTaxonomy(TaxonomyClient):
    """A `TaxonomyClient` that answers from its own in-memory state. Set `down` to raise `Unavailable`."""

    def __init__(self, *concepts: Concept) -> None:
        super().__init__()
        self.held = {c.id: c for c in concepts}
        self.number = 1
        self.down = False
        self.category_nodes: tuple[CategoryNode, ...] = ()
        self.category_of: dict[int, str] = {}
        self.phrases: dict[str, tuple[int, str]] = {}
        self.nearby: list[Near] = []
        self.meaning_down = False
        self.listed: tuple[Place, ...] = ()
        self.word_lists: dict[str, WordList] = {}
        self.found_words: dict[str, Found] = {}
        self.meaning_details: dict[str, MeaningDetail] = {}
        self.word_records: list[WordRecord] = []
        self.word_link_map: dict[str, WordLinks] = {}
        self.pronunciations_map: dict[tuple[str, str], Pronunciation] = {}
        self.colour_entries: tuple[ColourEntry, ...] = DEFAULT_COLOURS
        self.material_entries: list[Material] = []
        self.colouring_map: dict[int, Colouring] = {}
        # A game world's documents by slug, oldest revision first, and what each question is answered with, by what was
        # asked: working an answer out is the service's work, and a second copy of it here could differ.
        self.game_world_documents: dict[str, list[Json]] = {}
        self.whereabouts_map: dict[tuple[str, str], Whereabouts] = {}
        self.contents_map: dict[tuple[str, str], ThingContents] = {}
        self.route_map: dict[tuple[str, str, str, str], Route] = {}

    def _check_up(self) -> int:
        if self.down:
            raise Unavailable("strata-taxonomy is down")
        return self.number

    def _resolve(self, concept_id: int) -> Concept:
        if concept_id in self.held:
            return self.held[concept_id]
        for c in self.held.values():
            if concept_id in c.merged:
                return c
        raise Rejected(404, f"There is no concept {concept_id}.")

    def places(self) -> tuple[Place, ...]:
        self._check_up()
        return self.listed

    def understand(
        self, request: str, *, among: Collection[int] | None = None, meaning: bool = True, limit: int = 5
    ) -> Understood:
        self._check_up()
        text = " ".join(request.split()).lower()
        hit = name_table(self.held.values()).get(text)
        how = "name" if hit else ""
        if hit is None and text in self.phrases:
            hit, how = self.phrases[text], "variant"
        near = [n for n in self.nearby if among is None or n.concept_id in among] if meaning else []
        down = meaning and self.meaning_down
        if down:
            near = [replace(n, distance=None, close=False) for n in near if n.words]
        return Understood(
            request,
            hit[0] if hit else None,
            hit[1] if hit else "",
            how,
            tuple(near[:limit]),
            not down,
        )

    def concepts_version(self) -> int:
        return self._check_up()

    def concepts(self) -> ConceptBook:
        ver = self._check_up()
        return ConceptBook(ver, tuple(self.held.values()), name_table(self.held.values()))

    def concept(self, concept_id: int) -> Concept:
        self._check_up()
        return self._resolve(concept_id)

    def put(self, concept: Concept) -> Concept:
        self.held[concept.id] = concept
        self.number += 1
        return concept

    def _find(self, name: str, strict: bool) -> tuple[Concept, str] | None:
        for c in self.held.values():
            if name in (c.name, c.heading.lower()) or (not strict and name == c.plural.lower()):
                return c, ""
        if not strict:
            for c in self.held.values():
                for n in c.names:
                    if n.text == name and n.source not in ("keyword", "merged-word"):
                        return c, n.tags
        return None

    def ensure_concept(
        self, name: str, *, names: Sequence[ConceptName] = (), strict: bool = False, **fields: str
    ) -> Ensured:
        self._check_up()
        name = " ".join(name.split()).lower()
        found = self._find(name, strict)
        used = [i for c in self.held.values() for i in (c.id, *c.merged)]
        concept, tags = found or (Concept(max(used, default=0) + 1, name), "")
        blank = {k: v for k, v in fields.items() if k in (*_FILLED, "kind") and v and not getattr(concept, k)}
        if fields.get("kind") and not found:
            blank["kind"] = fields["kind"]
        concept = self.put(replace(concept, **blank))
        for n in names:
            concept = self.add_concept_name(concept.id, n)
        return Ensured(concept, tags, found is None)

    def add_concept_name(self, concept_id: int, name: ConceptName) -> Concept:
        self._check_up()
        concept = self._resolve(concept_id)
        text = " ".join(name.text.split()).lower()
        if text in (concept.name, concept.heading.lower(), *(n.text for n in concept.names)):
            return concept
        return self.put(replace(concept, names=(*concept.names, replace(name, text=text))))

    def remove_concept_name(self, concept_id: int, text: str) -> Concept:
        self._check_up()
        concept = self._resolve(concept_id)
        cleaned = " ".join(text.split()).lower()
        remaining = tuple(n for n in concept.names if n.text != cleaned)
        if len(remaining) == len(concept.names):
            raise Rejected(404, f"{concept.name} has no other name {text!r}.")
        return self.put(replace(concept, names=remaining))

    def change_concept(self, concept_id: int, **fields: str) -> Concept:
        self._check_up()
        return self.put(replace(self._resolve(concept_id), **fields))

    def merge_concepts(self, concept_id: int, other: int, tags: Sequence[str] = ()) -> Concept:
        self._check_up()
        concept, gone = self.held[concept_id], self.held.pop(other)
        meant = " ".join(sorted(tags))
        moved = [
            replace(
                n, source="merged-word" if n.source in ("keyword", "merged-word") else "merged", tags=n.tags or meant
            )
            for n in gone.names
        ]
        names = (*concept.names, ConceptName(gone.name, meant, "merged"), *moved)
        return self.put(replace(concept, names=names, merged={**concept.merged, **gone.merged, other: meant}))

    def lists(self) -> tuple[ListSummary, ...]:
        self._check_up()
        return tuple(
            ListSummary(name=wl.name, domain=wl.domain, items=len(wl.items), version=wl.version, path=wl.path)
            for wl in self.word_lists.values()
        )

    def word_list(self, name: str) -> WordList:
        self._check_up()
        if name not in self.word_lists:
            raise Rejected(404, f"There is no list called {name}.")
        return self.word_lists[name]

    def find(self, name: str) -> Found:
        self._check_up()
        return self.found_words.get(name, Found(name=name))

    def meaning(self, meaning_id: str) -> MeaningDetail:
        self._check_up()
        if meaning_id not in self.meaning_details:
            raise Rejected(404, f"There is no meaning {meaning_id}.")
        return self.meaning_details[meaning_id]

    def categories(self) -> CategoryBook:
        return CategoryBook(self._check_up(), self.category_nodes, dict(self.category_of))

    def colours(self) -> tuple[ColourEntry, ...]:
        self._check_up()
        return self.colour_entries

    def colouring(self, concept_ids: Sequence[int]) -> tuple[Colouring, ...]:
        self._check_up()
        out: list[Colouring] = []
        for cid in concept_ids:
            if cid in self.colouring_map:
                out.append(self.colouring_map[cid])
                continue
            concept = self._resolve(cid)
            if concept.world and concept.world.usual_colours:
                usual = tuple(c for c in concept.world.usual_colours if c != "own")
                out.append(Colouring(cid, False, usual))
            else:
                keeps = concept.category in ("animals-nature", "food-drink", "animals", "food", "nature", "plants")
                out.append(Colouring(cid, not keeps, ()))
        return tuple(out)

    def materials(self, family: str = "") -> tuple[Material, ...]:
        self._check_up()
        if not family:
            return tuple(self.material_entries)
        want = family.strip().lower()
        return tuple(m for m in self.material_entries if m.family == want)

    def plausible_materials(self, concept_id: int) -> PlausibleMaterials:
        self._check_up()
        concept = self._resolve(concept_id)
        if concept.world is None:
            return PlausibleMaterials()
        main = tuple(
            m
            for m in self.material_entries
            if m.name in concept.world.typical_materials or m.family in concept.world.typical_materials
        )
        parts: list[tuple[str, tuple[Material, ...]]] = []
        for part in concept.world.parts:
            part_concept = self.held.get(part.concept_id)
            if part_concept and part_concept.world:
                matched = tuple(
                    m
                    for m in self.material_entries
                    if m.name in part_concept.world.typical_materials
                    or m.family in part_concept.world.typical_materials
                )
                if matched:
                    parts.append((part.role or part.name, matched))
        return PlausibleMaterials(main=main, parts=tuple(parts))

    def world(self, concept_id: int) -> tuple[WorldFacts, ...]:
        self._check_up()
        concept = self._resolve(concept_id)
        rows: list[WorldFacts] = []
        if concept.world is not None:
            rows.append(concept.world)
        for key in sorted(concept.world_variants):
            rows.append(concept.world_variants[key])
        return tuple(rows)

    def set_world(
        self,
        concept_id: int,
        facts: WorldFacts,
        *,
        variant: str = "",
        parts: Sequence[PartInput] | None = None,
    ) -> WorldFacts:
        self._check_up()
        concept = self._resolve(concept_id)
        if parts is not None and not variant:
            resolved_parts: list[PartFact] = []
            for p in parts:
                if len(p) == 4:
                    pid, role, count, joint = p
                else:
                    pid, role, count = p
                    joint = None
                part_name = self.held[pid].name if pid in self.held else ""
                resolved_parts.append(PartFact(pid, part_name, role, count, joint))
            saved = replace(facts, variant="", parts=tuple(resolved_parts))
        elif variant:
            saved = replace(facts, variant=variant, parts=())
        else:
            existing_parts = concept.world.parts if concept.world else ()
            saved = replace(facts, variant="", parts=existing_parts)
        if not variant:
            self.put(replace(concept, world=saved))
        else:
            self.put(replace(concept, world_variants={**concept.world_variants, variant: saved}))
        return saved

    def delete_world(self, concept_id: int, *, variant: str = "") -> None:
        self._check_up()
        concept = self._resolve(concept_id)
        if not variant:
            if concept.world is None:
                raise Rejected(404, f"There are no world facts for {concept.name!r}.")
            self.put(replace(concept, world=None))
            return
        if variant not in concept.world_variants:
            raise Rejected(404, f"There are no world facts for {concept.name}|{variant!r}.")
        updated = {k: v for k, v in concept.world_variants.items() if k != variant}
        self.put(replace(concept, world_variants=updated))

    def world_gaps(
        self,
        *,
        word_list: str | None = None,
        require: Sequence[str] = (),
    ) -> WorldGapsReport:
        self._check_up()
        req = tuple(require) or ("size_m", "mass_kg")
        candidates: list[tuple[Concept | None, str]] = []
        if word_list is not None:
            wl = self.word_lists.get(word_list)
            if wl is None:
                raise Rejected(404, f"There is no list called {word_list}.")
            live = [
                c
                for c in sorted(self.held.values(), key=lambda x: (x.name, x.id))
                if not (c.world is not None and c.world.material_family is not None)
            ]
            for item in wl.items:
                matched: Concept | None = None
                if item.meaning:
                    matched = next((c for c in live if c.meaning == item.meaning), None)
                if matched is None:
                    keys = {k.strip().lower() for k in (item.label, item.id) if k.strip()}
                    matched = next(
                        (
                            c
                            for c in live
                            if c.name.strip().lower() in keys or any(n.text.strip().lower() in keys for n in c.names)
                        ),
                        None,
                    )
                candidates.append((matched, item.label or item.id))
        else:
            for c in sorted(self.held.values(), key=lambda x: (x.name, x.id)):
                if c.world is not None and c.world.material_family is not None:
                    continue
                candidates.append((c, c.name))

        found_gaps: list[WorldGap] = []
        with_world = 0
        for c, label in candidates:
            if c is None:
                found_gaps.append(WorldGap(concept_id=0, name=label, missing=req))
                continue
            if c.world is not None:
                with_world += 1
            missing: list[str] = []
            for field_name in req:
                if field_name == "meaning":
                    if not c.meaning:
                        missing.append(field_name)
                elif c.world is None:
                    missing.append(field_name)
                else:
                    val = getattr(c.world, field_name, None)
                    if val is None or val in ((), {}, []):
                        missing.append(field_name)
            if missing:
                found_gaps.append(WorldGap(concept_id=c.id, name=c.name, missing=tuple(missing)))
        checked = len(candidates)
        return WorldGapsReport(
            word_list=word_list,
            required=req,
            checked=checked,
            complete=checked - len(found_gaps),
            with_world=with_world,
            gaps=tuple(found_gaps),
        )

    @staticmethod
    def _record_age(rec: WordRecord) -> float | None:
        for entry in rec.lists:
            raw = entry.fields.get("age") or entry.fields.get("aoa")
            if raw is not None:
                try:
                    return float(raw)
                except ValueError:
                    continue
        return None

    @staticmethod
    def _sound_matches(sounds: tuple[str, ...], sound: str, where: str) -> bool:
        if where == "start":
            return bool(sounds) and sounds[0] == sound
        if where == "end":
            return bool(sounds) and sounds[-1] == sound
        if where == "middle":
            return len(sounds) >= 3 and sound in sounds[1:-1]
        return sound in sounds

    @staticmethod
    def _entry_matches(
        rec: WordRecord,
        word_list: str | None,
        level: int | None,
        phase: str | None,
    ) -> bool:
        if word_list is None and level is None and phase is None:
            return True
        entries = [e for e in rec.lists if word_list is None or e.list == word_list]
        if not entries:
            return False
        if level is not None and not any(e.fields.get("level") == str(level) for e in entries):
            return False
        return phase is None or any(e.fields.get("phase") == phase for e in entries)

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
        self._check_up()
        by_word = {r.word.lower(): r for r in self.word_records}
        rhyme_ref = by_word.get(rhymes_with.lower()) if rhymes_with else None
        start_ref = by_word.get(starts_like.lower()) if starts_like else None
        end_ref = by_word.get(ends_like.lower()) if ends_like else None
        if (
            (rhymes_with and (rhyme_ref is None or not rhyme_ref.rhyme))
            or (starts_like and (start_ref is None or not start_ref.sounds))
            or (ends_like and (end_ref is None or not end_ref.sounds))
        ):
            return WordPage(items=(), next=None, total=0)
        items: list[WordRecord] = []
        for rec in self.word_records:
            if sound and not self._sound_matches(rec.sounds, sound, where):
                continue
            if rhyme_ref is not None and (rec.word.lower() == rhyme_ref.word.lower() or rec.rhyme != rhyme_ref.rhyme):
                continue
            if start_ref is not None and (
                rec.word.lower() == start_ref.word.lower() or not rec.sounds or rec.sounds[0] != start_ref.sounds[0]
            ):
                continue
            if end_ref is not None and (
                rec.word.lower() == end_ref.word.lower() or not rec.sounds or rec.sounds[-1] != end_ref.sounds[-1]
            ):
                continue
            if spelling and spelling not in rec.spellings:
                continue
            if syllables is not None and rec.syllables != syllables:
                continue
            if not self._entry_matches(rec, word_list, level, phase):
                continue
            if max_age is not None:
                age = self._record_age(rec)
                if age is None or age > max_age:
                    continue
            if pictured is not None and rec.pictured != pictured:
                continue
            if not american and rec.british:
                continue
            items.append(rec)
        start = 0 if after is None else int(after)
        page = items[start : start + limit]
        nxt = str(start + limit) if start + limit < len(items) else None
        return WordPage(items=tuple(page), next=nxt, total=len(items))

    def word_links(
        self,
        word: str,
        *,
        pictured: bool | None = None,
        max_age: float | None = None,
        limit: int = 20,
    ) -> WordLinks:
        self._check_up()
        found = self.word_link_map.get(word, WordLinks(word=word))
        if pictured is None and max_age is None:
            return WordLinks(
                word=found.word,
                sounds=found.sounds,
                rhymes=found.rhymes[:limit],
                same_start=found.same_start[:limit],
                same_end=found.same_end[:limit],
            )
        by_word = {r.word: r for r in self.word_records}

        def _keep(names: tuple[str, ...]) -> tuple[str, ...]:
            kept: list[str] = []
            for n in names:
                rec = by_word.get(n)
                if rec is None:
                    continue
                if pictured is not None and rec.pictured != pictured:
                    continue
                if max_age is not None:
                    age = self._record_age(rec)
                    if age is None or age > max_age:
                        continue
                kept.append(n)
            return tuple(kept[:limit])

        return WordLinks(
            word=found.word,
            sounds=found.sounds,
            rhymes=_keep(found.rhymes),
            same_start=_keep(found.same_start),
            same_end=_keep(found.same_end),
        )

    def pronunciation(self, text: str, *, meaning: str = "") -> Pronunciation:
        self._check_up()
        return self.pronunciations_map.get((text, meaning), Pronunciation(text=text, status="missing"))

    def game_worlds(self) -> tuple[GameWorldSummary, ...]:
        self._check_up()
        return tuple(
            GameWorldSummary(
                slug=slug,
                id=str(docs[-1]["id"]),
                name=str(docs[-1]["name"]),
                description=str(docs[-1].get("description") or ""),
                things=len(docs[-1].get("things") or ()),
                revision=len(docs),
                revisions=tuple(range(1, len(docs) + 1)),
            )
            for slug, docs in sorted(self.game_world_documents.items())
            if docs
        )

    def game_world(self, slug: str, *, revision: int | None = None) -> Json:
        self._check_up()
        if revision is not None and revision < 1:
            raise Rejected(422, f"revision is a number from 1, not {revision}.")
        docs = self.game_world_documents.get(slug)
        if not docs:
            raise Rejected(404, f"There is no game world called {slug!r}.")
        number = len(docs) if revision is None else revision
        if not 1 <= number <= len(docs):
            raise Rejected(404, f"{docs[-1]['name']} has no revision {number}.")
        return copy.deepcopy(docs[number - 1])  # a revision never changes, whatever a caller does with its answer

    def where_in_world(self, slug: str, thing: str, *, revision: int | None = None) -> Whereabouts:
        return self._in_world(self.whereabouts_map, slug, revision, thing)

    def contents_in_world(self, slug: str, thing: str, *, revision: int | None = None) -> ThingContents:
        return self._in_world(self.contents_map, slug, revision, thing)

    def route_in_world(
        self, slug: str, start: str, end: str, *, mode: str = "walking", revision: int | None = None
    ) -> Route:
        if mode not in ("walking", "driving"):
            raise Rejected(422, f"mode is walking or driving, not {mode!r}.")
        return self._in_world(self.route_map, slug, revision, start, end, mode)

    def _in_world[A](self, answers: Mapping[Any, A], slug: str, revision: int | None, *asked: str) -> A:
        if not all(asked):  # the service's schema refuses an empty name before it looks for the world
            raise Rejected(422, "Say which thing: its name or id cannot be empty.")
        name = self.game_world(slug, revision=revision)["name"]
        if (slug, *asked) not in answers:
            raise Rejected(404, f"Nothing in {name} is called {asked[0]!r}.")
        return answers[(slug, *asked)]

    @contextlib.contextmanager
    def serve(self) -> Generator[str]:
        """Serve the `/api/v1` routes over HTTP on a free loopback port; yields the base URL."""
        memory = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, value: Any, status: int = 200) -> None:
                body = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _run(self, fn: Any) -> None:
                try:
                    self._answer(fn())
                except Rejected as e:
                    self._answer({"detail": str(e)}, status=e.status)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                query = urllib.parse.parse_qs(parsed.query)
                if path == "/api/v1/concepts/version":
                    return self._answer({"version": memory.number})
                if path == "/api/v1/concepts":
                    book = memory.concepts()
                    return self._answer(
                        {
                            "version": book.version,
                            "concepts": [asdict(c) for c in book.concepts],
                            "called": {k: list(v) for k, v in book.called.items()},
                        }
                    )
                if path == "/api/v1/places":
                    return self._answer([asdict(p) for p in memory.places()])
                if path == "/api/v1/categories":
                    return self._run(lambda: asdict(memory.categories()))
                if path == "/api/v1/colours":
                    return self._answer([asdict(c) for c in memory.colours()])
                if path == "/api/v1/colouring":
                    ids = [int(x) for x in query.get("concept", [])]
                    return self._run(lambda: [asdict(c) for c in memory.colouring(ids)])
                if path == "/api/v1/materials":
                    fam = query.get("family", [""])[0]
                    return self._answer([asdict(m) for m in memory.materials(fam)])
                if path == "/api/v1/world/gaps":
                    wl = query.get("list", [None])[0]
                    req = query.get("require", [])
                    return self._run(lambda: asdict(memory.world_gaps(word_list=wl, require=req)))
                if path == "/api/v1/game-worlds":
                    return self._run(lambda: [asdict(w) for w in memory.game_worlds()])
                if path.startswith("/api/v1/game-worlds/"):
                    slug, _, question = path.removeprefix("/api/v1/game-worlds/").partition("/")
                    slug = urllib.parse.unquote(slug)
                    # An empty value is a bad number, not a missing one, so it must not be dropped here.
                    query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                    asked = query.get("revision", [None])[0]
                    if asked is not None and not (asked.isascii() and asked.isdecimal() and int(asked) >= 1):
                        return self._answer({"detail": f"revision is a number from 1, not {asked!r}."}, status=422)
                    number = int(asked) if asked is not None else None
                    thing = query.get("thing", [""])[0]
                    start, end = (query.get(k, [""])[0] for k in ("start", "end"))
                    mode = query.get("mode", ["walking"])[0]

                    def _where() -> dict[str, Any]:
                        found = memory.where_in_world(slug, thing, revision=number)
                        at = found.position
                        return asdict(found) | {"position": dict(zip("xyz", at, strict=True)) if at else None}

                    questions: dict[str, Any] = {
                        "document": lambda: memory.game_world(slug, revision=number),
                        "where": _where,
                        "contents": lambda: asdict(memory.contents_in_world(slug, thing, revision=number)),
                        "route": lambda: asdict(memory.route_in_world(slug, start, end, mode=mode, revision=number)),
                    }
                    if question in questions:
                        return self._run(questions[question])
                if path == "/api/v1/lists":
                    return self._answer([asdict(x) for x in memory.lists()])
                if path.startswith("/api/v1/lists/"):
                    name = urllib.parse.unquote(path.removeprefix("/api/v1/lists/"))

                    def _word_list() -> dict[str, Any]:
                        wl = memory.word_list(name)
                        payload = asdict(wl)
                        payload["items"] = [
                            {**asdict(item), "names": [{"kind": k, "text": t} for k, t in item.names]}
                            for item in wl.items
                        ]
                        return payload

                    return self._run(_word_list)
                if path.startswith("/api/v1/meanings/"):
                    mid = urllib.parse.unquote(path.removeprefix("/api/v1/meanings/"))

                    def _meaning_json(m: Any) -> dict[str, Any]:
                        return {
                            "id": m.id,
                            "part_of_speech": m.part_of_speech,
                            "words": list(m.words),
                            "definition": m.definition,
                            "topic": m.topic,
                            "kind_of": list(m.kind_of),
                            "wikidata": m.wikidata,
                            "use": m.use,
                        }

                    def _meaning_detail() -> dict[str, Any]:
                        md = memory.meaning(mid)
                        return {
                            **_meaning_json(md.meaning),
                            "above": [_meaning_json(m) for m in md.above],
                            "kinds": [_meaning_json(m) for m in md.kinds],
                            "held_by_words": [{"id": i, "label": lbl} for i, lbl in md.words],
                            "held_by_pictures": [{"id": i, "label": lbl} for i, lbl in md.pictures],
                            "held_by_places": [{"id": i, "label": lbl} for i, lbl in md.places],
                        }

                    return self._run(_meaning_detail)
                if path == "/api/v1/find":
                    return self._answer(asdict(memory.find(query.get("name", [""])[0])))
                if path == "/api/v1/pronunciations":
                    return self._answer(
                        asdict(memory.pronunciation(query.get("text", [""])[0], meaning=query.get("meaning", [""])[0]))
                    )
                if path == "/api/v1/words":

                    def _opt_bool(key: str) -> bool | None:
                        vals = query.get(key)
                        if not vals:
                            return None
                        low = vals[0].strip().lower()
                        if low in ("true", "1", "yes"):
                            return True
                        if low in ("false", "0", "no"):
                            return False
                        return None

                    def _opt_int(key: str) -> int | None:
                        vals = query.get(key)
                        return int(vals[0]) if vals else None

                    def _opt_float(key: str) -> float | None:
                        vals = query.get(key)
                        return float(vals[0]) if vals else None

                    after = query.get("after", [None])[0]
                    limit = int(query.get("limit", ["50"])[0])
                    return self._answer(
                        asdict(
                            memory.words(
                                sound=query.get("sound", [""])[0],
                                where=query.get("where", ["any"])[0],
                                rhymes_with=query.get("rhymes_with", [""])[0],
                                starts_like=query.get("starts_like", [""])[0],
                                ends_like=query.get("ends_like", [""])[0],
                                spelling=query.get("spelling", [""])[0],
                                syllables=_opt_int("syllables"),
                                word_list=query.get("list", [None])[0],
                                level=_opt_int("level"),
                                phase=query.get("phase", [None])[0],
                                max_age=_opt_float("max_age"),
                                pictured=_opt_bool("pictured"),
                                american=bool(_opt_bool("american")),
                                after=after,
                                limit=limit,
                            )
                        )
                    )
                if path == "/api/v1/words/links":
                    pic_vals = query.get("pictured")
                    pic: bool | None = None
                    if pic_vals:
                        low = pic_vals[0].strip().lower()
                        pic = True if low in ("true", "1", "yes") else False if low in ("false", "0", "no") else None
                    age_vals = query.get("max_age")
                    lim_vals = query.get("limit")
                    return self._answer(
                        asdict(
                            memory.word_links(
                                query.get("word", [""])[0],
                                pictured=pic,
                                max_age=float(age_vals[0]) if age_vals else None,
                                limit=int(lim_vals[0]) if lim_vals else 20,
                            )
                        )
                    )
                if path.startswith("/api/v1/concepts/"):
                    parts = path.strip("/").split("/")[3:]
                    if len(parts) == 1:
                        return self._run(lambda: asdict(memory.concept(int(parts[0]))))
                    if len(parts) == 2 and parts[1] == "world":
                        return self._run(lambda: [asdict(w) for w in memory.world(int(parts[0]))])
                    if len(parts) == 2 and parts[1] == "materials":

                        def _plausible(cid: int = int(parts[0])) -> dict[str, Any]:
                            pl = memory.plausible_materials(cid)
                            return {
                                "main": [asdict(m) for m in pl.main],
                                "parts": {k: [asdict(m) for m in v] for k, v in pl.parts},
                            }

                        return self._run(_plausible)
                return self.send_error(404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/v1/understand":
                    return self._answer(asdict(memory.understand(body.pop("request"), **body)))
                parts = self.path.strip("/").split("/")[3:]
                if not parts:
                    names = [ConceptName(**n) for n in body.pop("names", [])]
                    made = memory.ensure_concept(body.pop("name"), names=names, **body)
                    return self._answer({"concept": asdict(made.concept), "tags": made.tags, "created": made.created})
                if parts[1:] == ["names"]:
                    return self._answer(asdict(memory.add_concept_name(int(parts[0]), ConceptName(**body))))
                if parts[1:] == ["merge"]:
                    return self._answer(asdict(memory.merge_concepts(int(parts[0]), body["other"], body["tags"])))
                return self.send_error(404)

            def do_PATCH(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._answer(asdict(memory.change_concept(int(self.path.rsplit("/", 1)[1]), **body)))

            def do_PUT(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                parts = parsed.path.strip("/").split("/")[3:]
                query = urllib.parse.parse_qs(parsed.query)
                if len(parts) == 2 and parts[1] == "world":
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    variant = query.get("variant", [""])[0]
                    raw_parts = body.pop("parts", None)
                    part_tuples = (
                        [(int(p["part_id"]), str(p.get("role", "")), p.get("count"), p.get("joint")) for p in raw_parts]
                        if raw_parts is not None
                        else None
                    )
                    facts = WorldFacts.from_json(body)
                    return self._run(
                        lambda: asdict(memory.set_world(int(parts[0]), facts, variant=variant, parts=part_tuples))
                    )
                return self.send_error(404)

            def do_DELETE(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                parts = parsed.path.strip("/").split("/")[3:]
                query = urllib.parse.parse_qs(parsed.query)
                if len(parts) == 2 and parts[1] == "names":
                    text = query.get("text", [""])[0]
                    return self._run(lambda: asdict(memory.remove_concept_name(int(parts[0]), text)))
                if len(parts) == 2 and parts[1] == "world":
                    variant = query.get("variant", [""])[0]
                    try:
                        memory.delete_world(int(parts[0]), variant=variant)
                    except Rejected as e:
                        return self._answer({"detail": str(e)}, status=e.status)
                    self.send_response(204)
                    self.end_headers()
                    return None
                return self.send_error(404)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
