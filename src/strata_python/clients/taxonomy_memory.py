"""strata-taxonomy's concepts in memory, for an app's tests. Standard library only.

    words = MemoryTaxonomy(Concept(1, "cat", names=(ConceptName("moggy"),)))
    library.vocabulary.client = words            # in the test's process
    with words.serve() as url:                   # or over HTTP, for a command run as a subprocess (STRATA_TAXONOMY_URL)

It makes and finds concepts as the service does for the simple cases; it knows nothing of meanings or the catalogue, and its `understand` recognises no places."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Collection, Generator, Sequence
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from strata_python.clients.taxonomy import (
    Concept,
    ConceptBook,
    ConceptName,
    Ensured,
    Near,
    Place,
    TaxonomyClient,
    Unavailable,
    Understood,
    name_table,
)

_FILLED = ("heading", "plural", "category", "subject_group", "meaning", "description", "variants")


class MemoryTaxonomy(TaxonomyClient):
    """A `TaxonomyClient` that answers from its own list. Set `down` to have it refuse as a stopped service does."""

    def __init__(self, *concepts: Concept) -> None:
        super().__init__()
        self.held = {c.id: c for c in concepts}
        self.number = 1
        self.down = False
        self.phrases: dict[str, tuple[int, str]] = {}  # what `understand` reads that no name is: a test's to set
        self.nearby: list[Near] = []  # what is near any request, closest first
        self.meaning_down = False
        self.listed: tuple[Place, ...] = ()  # what `places` answers

    def places(self) -> tuple[Place, ...]:
        self.concepts_version()
        return self.listed

    def understand(
        self, request: str, *, among: Collection[int] | None = None, meaning: bool = True, limit: int = 5
    ) -> Understood:
        self.concepts_version()
        text = " ".join(request.split()).lower()
        hit = name_table(self.held.values()).get(text)
        how = "name" if hit else ""
        if hit is None and text in self.phrases:
            hit, how = self.phrases[text], "variant"
        near = [n for n in self.nearby if among is None or n.concept_id in among] if meaning else []
        down = meaning and self.meaning_down
        if down:  # words still rank them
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
        if self.down:
            raise Unavailable("strata-taxonomy is down")
        return self.number

    def concepts(self) -> ConceptBook:
        return ConceptBook(self.concepts_version(), tuple(self.held.values()))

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
        self.concepts_version()
        name = " ".join(name.split()).lower()
        found = self._find(name, strict)
        used = [i for c in self.held.values() for i in (c.id, *c.merged)]  # an id is never used again
        concept, tags = found or (Concept(max(used, default=0) + 1, name), "")
        blank = {k: v for k, v in fields.items() if k in (*_FILLED, "kind") and v and not getattr(concept, k)}
        if fields.get("kind") and not found:
            blank["kind"] = fields["kind"]
        concept = self.put(replace(concept, **blank))
        for n in names:
            concept = self.add_concept_name(concept.id, n)
        return Ensured(concept, tags, found is None)

    def add_concept_name(self, concept_id: int, name: ConceptName) -> Concept:
        concept = self.held[concept_id]
        text = " ".join(name.text.split()).lower()
        if text in (concept.name, concept.heading.lower(), *(n.text for n in concept.names)):
            return concept
        return self.put(replace(concept, names=(*concept.names, replace(name, text=text))))

    def change_concept(self, concept_id: int, **fields: str) -> Concept:
        return self.put(replace(self.held[concept_id], **fields))

    def merge_concepts(self, concept_id: int, other: int, tags: Sequence[str] = ()) -> Concept:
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

    @contextlib.contextmanager
    def serve(self) -> Generator[str]:
        """The concept routes over HTTP on a free loopback port; yields the base URL."""
        memory = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, value: Any) -> None:
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/v1/concepts/version":
                    return self._answer({"version": memory.number})
                if self.path == "/api/v1/concepts":
                    book = memory.concepts()
                    return self._answer({"version": book.version, "concepts": [asdict(c) for c in book.concepts]})
                if self.path == "/api/v1/places":
                    return self._answer([asdict(p) for p in memory.places()])
                return self.send_error(404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/v1/understand":
                    return self._answer(asdict(memory.understand(body.pop("request"), **body)))
                parts = self.path.strip("/").split("/")[3:]  # after api/v1/concepts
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
