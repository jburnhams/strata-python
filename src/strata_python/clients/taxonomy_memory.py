"""strata-taxonomy's concepts, world model, colours, materials and lists in memory, for an app's tests. Standard library only.

    words = MemoryTaxonomy(Concept(1, "cat", names=(ConceptName("moggy"),)))
    library.vocabulary.client = words            # in the test's process
    with words.serve() as url:                   # or over HTTP, for a command run as a subprocess (STRATA_TAXONOMY_URL)

Implements every public `TaxonomyClient` method so tests run hermetically and `assert_test_double_matches_client`
passes with zero drift."""

from __future__ import annotations

import contextlib
import json
import threading
import urllib.parse
from collections.abc import Collection, Generator, Sequence
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from strata_python.clients.taxonomy import (
    ColourEntry,
    Colouring,
    Concept,
    ConceptBook,
    ConceptName,
    Ensured,
    Found,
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
    TaxonomyClient,
    Unavailable,
    Understood,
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
        found_gaps: list[WorldGap] = []
        checked = 0
        with_world = 0
        for c in sorted(self.held.values(), key=lambda x: (x.name, x.id)):
            if c.world is not None and c.world.material_family is not None:
                continue
            checked += 1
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
        return WorldGapsReport(
            word_list=word_list,
            required=req,
            checked=checked,
            complete=checked - len(found_gaps),
            with_world=with_world,
            gaps=tuple(found_gaps),
        )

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
        del where, rhymes_with, starts_like, ends_like, level, phase, max_age
        items: list[WordRecord] = []
        for rec in self.word_records:
            if sound and sound not in rec.sounds:
                continue
            if spelling and spelling not in rec.spellings:
                continue
            if syllables is not None and rec.syllables != syllables:
                continue
            if word_list is not None and not any(e.list == word_list for e in rec.lists):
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
        del pictured, max_age
        found = self.word_link_map.get(word, WordLinks(word=word))
        return WordLinks(
            word=found.word,
            sounds=found.sounds,
            rhymes=found.rhymes[:limit],
            same_start=found.same_start[:limit],
            same_end=found.same_end[:limit],
        )

    def pronunciation(self, text: str, *, meaning: str = "") -> Pronunciation:
        self._check_up()
        return self.pronunciations_map.get((text, meaning), Pronunciation(text=text, status="missing"))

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
                    return self._answer(asdict(memory.world_gaps(word_list=wl, require=req)))
                if path == "/api/v1/lists":
                    return self._answer([asdict(x) for x in memory.lists()])
                if path.startswith("/api/v1/lists/"):
                    name = urllib.parse.unquote(path.removeprefix("/api/v1/lists/"))
                    return self._run(lambda: asdict(memory.word_list(name)))
                if path == "/api/v1/find":
                    return self._answer(asdict(memory.find(query.get("name", [""])[0])))
                if path == "/api/v1/pronunciations":
                    return self._answer(
                        asdict(memory.pronunciation(query.get("text", [""])[0], meaning=query.get("meaning", [""])[0]))
                    )
                if path == "/api/v1/words":
                    after = query.get("after", [None])[0]
                    limit = int(query.get("limit", ["50"])[0])
                    return self._answer(asdict(memory.words(after=after, limit=limit)))
                if path == "/api/v1/words/links":
                    return self._answer(asdict(memory.word_links(query.get("word", [""])[0])))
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
