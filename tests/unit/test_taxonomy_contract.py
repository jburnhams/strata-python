"""Contract tests locking `TaxonomyClient`, `MemoryTaxonomy`, and serializers to `strata-taxonomy`'s OpenAPI schema."""
# ruff: noqa: RUF001 - IPA length mark in sample pronunciation

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from strata_python.clients import _taxonomy_types as _types
from strata_python.clients.taxonomy import (
    TAXONOMY_SCHEMA_MODELS,
    TAXONOMY_V1_ROUTES,
    ColourEntry,
    Concept,
    ConceptName,
    Found,
    ListItem,
    ListSummary,
    Material,
    PartFact,
    Place,
    Pronunciation,
    Rejected,
    TaxonomyClient,
    Unavailable,
    WordLinks,
    WordList,
    WordListEntry,
    WordRecord,
    WorldFacts,
)
from strata_python.clients.taxonomy_memory import MemoryTaxonomy
from strata_python.testing import (
    assert_client_covers_openapi,
    assert_test_double_matches_client,
)

TAXONOMY_SCHEMA = Path(__file__).parents[1] / "schemas" / "strata-taxonomy.openapi.json"


def test_taxonomy_client_covers_full_openapi_and_memory_double() -> None:
    assert_client_covers_openapi(
        TAXONOMY_SCHEMA,
        client_routes=TAXONOMY_V1_ROUTES,
        model_fields=TAXONOMY_SCHEMA_MODELS,
        client_cls=TaxonomyClient,
        path_prefix="/api/v1",
    )
    assert_test_double_matches_client(TaxonomyClient, MemoryTaxonomy)


def test_world_facts_to_json_serializes_every_openapi_input_field() -> None:
    doc: dict[str, Any] = json.loads(TAXONOMY_SCHEMA.read_text(encoding="utf-8"))
    expected = set(doc["components"]["schemas"]["WorldFactsIn"]["properties"])
    facts = WorldFacts(
        measure="h",
        size_m=2.05,
        mass_kg=0.0,
        shape_hint="box",
        restitution=0.1,
        friction=0.6,
        material_family="wood",
        density_kg_m3=700.0,
        typical_materials=("wood",),
        usual_colours=("brown",),
        affordances=("openable",),
        wear_slot="hands",
        actions=("open",),
        states=("open", "closed"),
        sound_actions={"use": "creak"},
        basis="typical",
        source="test",
    )
    payload: _types.WorldFactsIn = facts.to_json(parts=[(2, "grip", 1, "hinge")])
    assert set(payload) == expected
    assert payload.get("parts") == [{"part_id": 2, "role": "grip", "count": 1, "joint": "hinge"}]


def test_memory_taxonomy_and_http_serve_cover_all_routes() -> None:
    door = Concept(1, "door", meaning="oewn-03226149-n", kind_of=("barrier",), pronunciation="/dɔː/")
    handle = Concept(2, "handle", category="objects")
    oak = Material(3, "oak", "wood", 700.0, 0.5, 0.1, "estimate", "handbook")
    mem = MemoryTaxonomy(door, handle, Concept(3, "oak", category="material", world=WorldFacts(material_family="wood")))
    mem.material_entries.append(oak)
    mem.listed = (Place("France", iso3="FRA"),)
    mem.word_lists["picture-words"] = WordList(
        name="picture-words",
        version="v1",
        items=(ListItem(id="door", label="door", pronunciation="/dɔː/"),),
        meanings={},
        domain="learning",
        path="domains/learning/wordlists/picture-words.csv",
    )
    mem.found_words["door"] = Found(name="door")
    mem.word_records.append(
        WordRecord(
            word="cat",
            ipa="/kæt/",
            sounds=("k", "a", "t"),
            spellings=("c", "a", "t"),
            syllables=1,
            pictured=True,
            lists=(WordListEntry(list="picture-words", id="cat"),),
        )
    )
    mem.word_link_map["cat"] = WordLinks(word="cat", rhymes=("hat", "bat"))
    mem.pronunciations_map[("door", "")] = Pronunciation(text="door", status="said", ipa="/dɔː/")

    with mem.serve() as url:
        client = TaxonomyClient(url)
        assert client.concept(1).kind_of == ("barrier",)
        assert client.concept(1).pronunciation == "/dɔː/"
        assert any(c.name == "grey" and "gray" in c.aliases for c in client.colours())
        assert client.colouring([1, 2])[0].any_colour is True
        assert client.materials("wood") == (oak,)
        got_lists = client.lists()
        assert len(got_lists) == 1
        assert (
            got_lists[0].name,
            got_lists[0].domain,
            got_lists[0].items,
            got_lists[0].version,
            got_lists[0].path,
        ) == (
            "picture-words",
            "learning",
            1,
            "v1",
            "domains/learning/wordlists/picture-words.csv",
        )
        assert isinstance(got_lists[0], ListSummary)
        assert client.word_list("picture-words").name == "picture-words"
        assert client.find("door").name == "door"
        assert client.pronunciation("door").ipa == "/dɔː/"
        assert [w.word for w in client.words(limit=10).items] == ["cat"]
        assert client.word_links("cat").rhymes == ("hat", "bat")

        saved = client.set_world(
            1,
            WorldFacts(
                measure="h",
                size_m=2.05,
                mass_kg=0.0,
                typical_materials=("wood",),
                usual_colours=("brown",),
                affordances=("openable",),
                states=("open", "closed"),
            ),
            parts=[(2, "grip", 1, "hinge")],
        )
        assert saved.parts == (PartFact(2, "handle", "grip", 1, "hinge"),)
        assert client.plausible_materials(1).main == (oak,)
        assert client.colouring([1])[0].usual == ("brown",)
        gaps = client.world_gaps(require=["size_m", "mass_kg"])
        assert {g.name for g in gaps.gaps} == {"handle"}

        with_alias = client.add_concept_name(1, ConceptName("portal", source="added"))
        assert any(n.text == "portal" for n in with_alias.names)
        without_alias = client.remove_concept_name(1, "portal")
        assert all(n.text != "portal" for n in without_alias.names)
        with pytest.raises(Rejected):
            client.remove_concept_name(1, "nope")

        client.delete_world(1)
        assert client.world(1) == ()
        with pytest.raises(Rejected):
            client.delete_world(1)
        with pytest.raises(Rejected):
            client.word_list("missing")

    # Direct MemoryTaxonomy.down check.
    mem.down = True
    with pytest.raises(Unavailable):
        mem.colours()
    assert isinstance(ColourEntry("red", "#d32f2f"), ColourEntry)


def test_contract_helpers_detect_drift() -> None:
    schema = {
        "openapi": "3.1.0",
        "paths": {"/api/v1/foo": {"get": {"responses": {"200": {}}}}},
        "components": {"schemas": {"Foo": {"type": "object", "properties": {"id": {"type": "integer"}, "x": {}}}}},
    }

    class PartialClient:
        def foo(self) -> None:
            pass

    class MissingDouble:
        pass

    with pytest.raises(AssertionError, match="missing fields from Foo: id, x"):
        assert_client_covers_openapi(
            schema,
            client_routes={("GET", "/api/v1/foo"): "foo"},
            model_fields={"Foo": PartFact},
            client_cls=PartialClient,
        )
    with pytest.raises(AssertionError, match="missing method 'foo'"):
        assert_test_double_matches_client(PartialClient, MissingDouble)
