"""strata_python.clients.taxonomy against a real FastAPI stand-in on loopback (`live_app`), whose answers are the
shapes strata-taxonomy's own tests hold it to."""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from fastapi import FastAPI, HTTPException, Query

from strata_python.clients import taxonomy
from strata_python.clients.taxonomy import (
    Colouring,
    Concept,
    ConceptName,
    Material,
    Near,
    PartFact,
    Place,
    PlausibleMaterials,
    TaxonomyClient,
    Understood,
    WorldFacts,
    name_table,
)
from strata_python.clients.taxonomy_memory import MemoryTaxonomy

PIG = {
    "id": "oewn-3-n",
    "part_of_speech": "noun",
    "words": ["pig", "hog"],
    "definition": "a farm animal",
    "topic": "animal",
    "kind_of": ["oewn-2-n"],
    "wikidata": "Q787",
}
ANIMAL = {**PIG, "id": "oewn-2-n", "words": ["animal"], "definition": "it moves", "kind_of": [], "wikidata": None}
GREED = {**PIG, "id": "oewn-5-v", "part_of_speech": "verb", "definition": "to eat greedily", "wikidata": None}
PICTURE = {
    "id": "12",
    "name": "pig",
    "heading": "pig",
    "by": "name",
    "relation": "exact",
    "variant_of": None,
    "variant": "body",
}


def _found(name: str) -> dict[str, Any]:
    answer: dict[str, Any] = {"name": name, "pictures": [], "words": [], "meanings": []}
    if name == "pig":
        answer["pictures"] = [PICTURE]
        answer["words"] = [{"list": "picture-words", "id": "pig", "label": "pig", "fields": {"category": "animal"}}]
        answer["meanings"] = [{**GREED, "use": "also"}, {**PIG, "use": "main"}]
    if name == "hog & co":  # two meanings, and nobody has settled which is usual
        answer["meanings"] = [{**PIG, "use": None}, {**GREED, "use": None}]
    if name == "beast":
        answer["meanings"] = [{**ANIMAL, "use": None}]
    return answer


@pytest.fixture
def base(live_app, monkeypatch):
    app = FastAPI()
    summary = {"name": "pictures", "domain": "pictures", "path": "domains/pictures/concepts.csv", "version": "abc"}
    names = [{"kind": "keyword", "text": "farm"}, {"kind": "plural", "text": "pigs"}]
    item = {"id": "12", "label": "pig", "status": None, "names": names, "fields": {"subject_group": "animal"}}

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/v1/lists")
    def lists():
        return [{**summary, "items": 1}]

    @app.get("/api/v1/lists/{name}")
    def one(name: str):
        if name != "pictures":
            raise HTTPException(404, f"There is no list called {name}.")
        items = [{**item, "meaning": "oewn-3-n", "relation": "exact", "also": ["oewn-5-v"]}]
        return {**summary, "items": items, "meanings": {"oewn-3-n": PIG, "oewn-5-v": GREED}, "newer_field": 1}

    @app.get("/api/v1/find")
    def find(name: str):
        return _found(name)

    @app.get("/api/v1/meanings/{key}")
    def meaning(key: str):
        held = {"held_by_words": [{"id": "pig", "label": "pig"}], "held_by_pictures": [{"id": "12", "label": "pig"}]}
        return {**PIG, "id": key, "above": [ANIMAL], "kinds": [], **held, "held_by_places": []}

    with live_app(app) as url:
        monkeypatch.setenv("STRATA_TAXONOMY_URL", url)
        yield url


def test_a_whole_list_with_what_its_items_mean(base: str):
    assert taxonomy.available()
    assert [(x.name, x.items, x.version) for x in taxonomy.lists()] == [("pictures", 1, "abc")]
    pictures = taxonomy.word_list("pictures", app="myapp")
    (pig,) = pictures.items
    assert (pictures.version, pictures.raw["newer_field"]) == ("abc", 1)
    assert (pig.label, pig.fields["subject_group"], pig.status, pig.relation) == ("pig", "animal", None, "exact")
    assert (pig.named("plural"), pig.named("keyword"), pig.also) == (("pigs",), ("farm",), ("oewn-5-v",))
    assert pig.meaning is not None
    assert pictures.meanings[pig.meaning].words == ("pig", "hog")
    with pytest.raises(taxonomy.Rejected, match="no list called words") as refused:
        taxonomy.word_list("words")
    assert refused.value.status == 404


def test_one_word_and_which_of_its_meanings_is_usual(base: str):
    pig = taxonomy.find("pig")
    assert pig.picture is not None
    assert (pig.picture.name, pig.picture.by, pig.picture.variant) == ("pig", "name", "body")
    assert [(w.list, w.label, w.fields["category"]) for w in pig.words] == [("picture-words", "pig", "animal")]
    assert pig.meaning is not None
    assert (pig.meaning.id, pig.meaning.wikidata) == ("oewn-3-n", "Q787")  # the main one, wherever it is listed
    unsettled = taxonomy.find("hog & co")
    assert (unsettled.name, len(unsettled.meanings), unsettled.meaning) == ("hog & co", 2, None)
    only = taxonomy.find("beast").meaning
    assert only is not None
    assert only.definition == "it moves"
    nothing = taxonomy.find("zzz")
    assert (nothing.picture, nothing.meaning, nothing.words) == (None, None, ())


def test_a_meaning_in_its_place(base: str):
    pig = taxonomy.meaning("oewn-3-n")
    assert (pig.meaning.definition, [m.id for m in pig.above], pig.kinds) == ("a farm animal", ["oewn-2-n"], ())
    assert (pig.words, pig.pictures, pig.places) == ((("pig", "pig"),), (("12", "pig"),), ())
    assert taxonomy.TaxonomyClient().url() == base


def test_a_service_that_is_down_says_so(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STRATA_TAXONOMY_URL", "http://127.0.0.1:1")
    assert not taxonomy.available()
    with pytest.raises(taxonomy.Unavailable, match="is not reachable"):
        taxonomy.TaxonomyClient(retries=0).lists()


def test_what_an_app_has_nothing_for():
    item = taxonomy.ListItem
    sheep = item(id="sheep", label="sheep", meaning="m-sheep")
    palm = item(id="palm", label="palm", meaning="m-hand-palm")
    tv = item(id="tv", label="TV", names=(("alias", "Television"), ("keyword", "screen")))
    kite = item(id="kite", label="kite", meaning="m-kite")
    wanted = (sheep, palm, tv, kite)
    assert taxonomy.missing(wanted, meanings=(), names={}) == wanted
    # An ewe's picture shows a sheep; a palm tree is another thing with the name; an unread "kite" is taken at its word.
    names = {"ewe": "m-sheep", "palm": "m-tree", "television": "m-tv", "kite": None}
    assert taxonomy.missing(wanted, meanings={"m-sheep", "m-tree", "m-tv"}, names=names) == (palm,)
    assert taxonomy.missing((tv,), meanings=(), names={"screen": None}) == (tv,)  # a search word names nothing


def test_the_memory_fake_answers_understanding_and_places_over_http() -> None:
    words = MemoryTaxonomy(Concept(1, "apple", names=(ConceptName("pomme", "green"),)))
    words.listed = (Place("France", iso3="FRA", preferred=("France",), common=("la france",)),)
    words.nearby = [Near(1, "apple", 0.2, True)]
    with words.serve() as url:
        client = TaxonomyClient(url)
        assert client.places() == words.listed
        got = client.understand("pomme", among=[1])
        assert (got.concept_id, got.tags, got.how, got.nearest) == (1, "green", "name", (words.nearby[0],))
        assert client.understand("nothing", meaning=False).concept_id is None
        assert client.concepts().concepts


def test_the_services_name_table_is_read_and_a_place() -> None:
    got = Understood.from_json(
        {"request": "map of france", "place": {"name": "France", "kind": "country", "common": ["la france"]}}
    )
    assert got.place
    assert got.place.common == ("la france",)
    assert got.concept_id is None
    assert got.meaning_available


def test_a_name_table_reads_headings_first_and_never_search_words() -> None:
    concepts = [
        Concept(2, "paw print", plural="paw prints", names=(ConceptName("paw prints", "several"),)),
        Concept(1, "cat", heading="Cat", names=(ConceptName("animal", source="keyword"),)),
    ]
    assert name_table(concepts) == {"cat": (1, ""), "paw print": (2, ""), "paw prints": (2, "several")}


def test_a_plural_that_is_the_name_is_not_read_as_a_variant() -> None:
    sheep = Concept(1, "sheep", plural="sheep", names=(ConceptName("sheep", "farm"),))
    assert name_table([sheep]) == {"sheep": (1, "")}


def test_world_facts_round_trip(live_app) -> None:
    stored: dict[tuple[int, str], dict[str, Any]] = {}
    app = FastAPI()

    @app.get("/api/v1/concepts/{concept_id}/world")
    def get_world(concept_id: int):
        return [v for (cid, _), v in sorted(stored.items()) if cid == concept_id]

    @app.put("/api/v1/concepts/{concept_id}/world")
    def put_world(concept_id: int, body: dict[str, Any], variant: str = ""):
        parts = [
            {"concept_id": p["part_id"], "name": "leg", "role": p["role"], "count": p["count"]}
            for p in body.get("parts") or []
        ]
        prev = stored.get((concept_id, variant), {}).get("parts", [])
        row = {
            "variant": variant,
            "measure": body.get("measure"),
            "size_m": body.get("size_m"),
            "mass_kg": body.get("mass_kg"),
            "shape_hint": body.get("shape_hint"),
            "restitution": body.get("restitution"),
            "friction": body.get("friction"),
            "typical_materials": body.get("typical_materials", []),
            "affordances": body.get("affordances", []),
            "sound_actions": body.get("sound_actions", {}),
            "parts": parts if "parts" in body else prev,
            "basis": body.get("basis", "typical"),
            "source": body.get("source", ""),
        }
        stored[(concept_id, variant)] = row
        return row

    @app.delete("/api/v1/concepts/{concept_id}/world", status_code=204)
    def delete_world(concept_id: int, variant: str = ""):
        if (concept_id, variant) not in stored:
            raise HTTPException(404, "not found")
        del stored[(concept_id, variant)]

    with live_app(app) as url:
        client = TaxonomyClient(url)
        assert client.world(1) == ()
        facts = WorldFacts(
            measure="h",
            size_m=0.75,
            mass_kg=18.0,
            shape_hint="compound",
            restitution=0.1,
            friction=0.6,
            typical_materials=("wood",),
            affordances=("support_surface",),
            sound_actions={"impact": "knock"},
            basis="measured",
            source="tape",
        )
        saved = client.set_world(1, facts, parts=[(2, "support", 4)])
        assert saved.parts == (PartFact(2, "leg", "support", 4),)
        # Leaving parts=None preserves existing parts.
        updated = client.set_world(1, WorldFacts(measure="h", size_m=0.76, mass_kg=18.0))
        assert updated.parts == (PartFact(2, "leg", "support", 4),)
        coffee = client.set_world(1, WorldFacts(measure="h", size_m=0.45, mass_kg=6.0), variant="coffee")
        assert coffee.variant == "coffee"
        assert [w.variant for w in client.world(1)] == ["", "coffee"]
        parsed = Concept.from_json(
            {"id": 1, "name": "table", "world": stored[(1, "")], "world_variants": {"coffee": stored[(1, "coffee")]}}
        )
        assert parsed.world is not None
        assert parsed.world.size_m == 0.76
        assert parsed.world_variants["coffee"].size_m == 0.45
        client.delete_world(1, variant="coffee")
        assert [w.variant for w in client.world(1)] == [""]
        with pytest.raises(taxonomy.Rejected):
            client.delete_world(1, variant="missing")
        # Older server responses without world fields still parse cleanly.
        bare = Concept.from_json({"id": 2, "name": "leg"})
        assert bare.world is None
        assert dict(bare.world_variants) == {}


def test_colouring_is_asked_in_batches(live_app) -> None:
    app = FastAPI()

    @app.get("/api/v1/colouring")
    def colouring(concept: Annotated[list[int], Query()]) -> list[dict[str, Any]]:
        assert len(concept) <= 100
        return [{"concept_id": i, "any_colour": i != 1, "usual": ["gold"] if i == 1 else []} for i in concept]

    with live_app(app) as url:
        found = TaxonomyClient(url).colouring(list(range(150)))
    assert [c.concept_id for c in found] == list(range(150))
    assert found[1] == Colouring(1, False, ("gold",))


def test_materials_and_what_a_thing_is_plausibly_made_of(live_app) -> None:
    app = FastAPI()
    oak = {"concept_id": 1, "name": "oak", "family": "wood", "density_kg_m3": 700}

    @app.get("/api/v1/materials")
    def materials(family: str = "") -> list[dict[str, Any]]:
        return [oak] if family in ("", "wood") else []

    @app.get("/api/v1/concepts/{id}/materials")
    def plausible(id: int) -> dict[str, Any]:
        return {"main": [oak], "parts": {"legs": [oak]}}

    with live_app(app) as url:
        client = TaxonomyClient(url)
        assert client.materials() == (Material(1, "oak", "wood", 700.0),)
        assert client.materials("metal") == ()
        found = client.plausible_materials(5)
    assert found == PlausibleMaterials(
        (Material(1, "oak", "wood", 700.0),), (("legs", (Material(1, "oak", "wood", 700.0),)),)
    )


def test_the_category_tree_comes_back_with_the_node_of_each_concept():
    mem = MemoryTaxonomy()
    mem.category_nodes = (taxonomy.CategoryNode("animals", "Animals", synsets=("oewn-00015568-n",)),)
    mem.category_of = {7: "animals"}
    with mem.serve() as url:
        assert taxonomy.TaxonomyClient(url).categories() == mem.categories()
