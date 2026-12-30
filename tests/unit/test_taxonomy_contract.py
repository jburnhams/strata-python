"""Contract tests locking `TaxonomyClient`, `MemoryTaxonomy`, and serializers to `strata-taxonomy`'s OpenAPI schema."""
# ruff: noqa: RUF001 - IPA length mark in sample pronunciation

from __future__ import annotations

import json
import urllib.error
import urllib.request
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
    GameWorldSummary,
    HolderStep,
    ListItem,
    ListSummary,
    Material,
    Meaning,
    MeaningDetail,
    PartFact,
    Place,
    Pronunciation,
    Rejected,
    Route,
    RouteLeg,
    TaxonomyClient,
    ThingContents,
    ThingRef,
    Unavailable,
    Whereabouts,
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
        # Where each fact came from is for whoever mends the facts in the server; no app reads it.
        ignore_fields={"WorldFactsOut": {"origins"}},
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


def test_a_game_world_is_read_and_asked_about() -> None:
    fork, drawer = (
        ThingRef("urn:strata:instance:fork-1", "item", "Fork"),
        ThingRef("urn:strata:instance:drawer-1", "part"),
    )
    town = ThingRef("urn:strata:world:town", "world", "Town")
    inside = Whereabouts(
        fork, (HolderStep("inside", drawer), HolderStep("inside", town)), (1.0, 0.5, -2.0), "Fork: in."
    )
    held = ThingContents(drawer, "known", (fork,), True)
    leg = RouteLeg(ThingRef("l", "network-link"), ThingRef("n", "network-node"), 5.0, "start", "footpath")
    walk = Route(fork, drawer, "walking", True, 5.0, (leg,), "Go along the footpath for 5 m.")
    mem = MemoryTaxonomy()
    first: dict[str, Any] = {"id": town.id, "name": "Town", "revision": 1, "things": []}
    mem.game_world_documents["town"] = [first, {**first, "revision": 2, "things": [{"id": fork.id, "type": "item"}]}]
    mem.whereabouts_map["town", "Fork"] = inside
    mem.whereabouts_map["town", "Town"] = Whereabouts(town, (), None, "")
    mem.contents_map["town", "drawer-1"] = held
    mem.route_map["town", "a", "b", "walking"] = walk
    with mem.serve() as url:
        client = TaxonomyClient(url)
        assert client.game_worlds() == mem.game_worlds()
        assert client.game_worlds()[0].revisions == (1, 2)
        assert client.game_world("town")["things"][0]["id"] == fork.id
        assert client.game_world("town", revision=1) == first
        mem.game_world("town", revision=1)["things"].append("a caller's own")
        assert client.game_world("town", revision=1)["things"] == []
        mem.game_world_documents["old town"] = [first]
        assert client.game_world("old town") == first
        mem.game_world_documents["empty"] = []
        assert [w.slug for w in client.game_worlds()] == ["old town", "town"]
        for ask in (client, mem):  # the same refusal in process as over HTTP
            for bad in (
                lambda ask=ask: ask.game_world("town", revision=0),
                lambda ask=ask: ask.where_in_world("town", ""),
                lambda ask=ask: ask.route_in_world("town", "a", "b", mode="flying"),
            ):
                with pytest.raises(Rejected) as refused:
                    bad()
                assert refused.value.status == 422
        for query in ("revision=", "revision=%D9%A1", "revision=bad"):
            with pytest.raises(urllib.error.HTTPError) as http:
                urllib.request.urlopen(f"{url}/api/v1/game-worlds/town/document?{query}")
            assert http.value.code == 422
            http.value.close()
        assert client.where_in_world("town", "Fork") == inside
        assert client.where_in_world("town", "Town").position is None
        assert client.contents_in_world("town", "drawer-1", revision=2) == held
        assert client.route_in_world("town", "a", "b") == walk
        for missing in (
            lambda: client.game_world("atlantis"),
            lambda: client.game_world("town", revision=3),
            lambda: client.where_in_world("town", "spoon"),
            lambda: client.route_in_world("town", "a", "b", mode="driving"),
        ):
            with pytest.raises(Rejected) as absent:
                missing()
            assert absent.value.status == 404
    draft = GameWorldSummary.from_json(
        {"slug": "bay", "id": "b", "name": "Bay", "description": "By the sea", "things": 3, "unpublished": True}
    )
    assert draft == GameWorldSummary("bay", "b", "Bay", "By the sea", 3, None, (), True)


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


def test_positional_constructors_and_memory_http_filters_and_meanings() -> None:
    # Existing positional constructor slots from v1.6.x stay intact.
    wf = WorldFacts("", "h", 1.0, 2.0, None, None, None, ("wood",))
    assert wf.typical_materials == ("wood",)
    assert wf.material_family is None
    c = Concept(1, "box", "", "", "illustration", "objects", "", "", "", "", (), {}, wf, {})
    assert c.world == wf
    assert c.pronunciation is None
    assert c.kind_of == ()
    ls = ListSummary("pw", "learning", 1, "v1", {"k": "v"})
    assert ls.raw == {"k": "v"}
    assert ls.path == ""
    li = ListItem("door", "door", None, (), {}, None, None, (), {"k": "v"})
    assert li.raw == {"k": "v"}
    assert li.pronunciation is None
    wl = WordList("pw", "v1", (li,), {}, {"k": "v"})
    assert wl.raw == {"k": "v"}
    assert wl.domain == ""

    # MemoryTaxonomy HTTP endpoints: meanings, ListItem.names, word_gaps(word_list), words/word_links filters.
    door = Concept(1, "door", meaning="oewn-door", world=WorldFacts(measure="h", size_m=2.0, mass_kg=0.0))
    cup = Concept(2, "cup", meaning="oewn-cup")
    mem = MemoryTaxonomy(door, cup)
    mem.meaning_details["oewn-door"] = MeaningDetail(
        meaning=Meaning(id="oewn-door", part_of_speech="noun", words=("door",), definition="a swinging barrier"),
        above=(Meaning(id="oewn-barrier", part_of_speech="noun", words=("barrier",), definition="a blocker"),),
        words=(("w1", "door"),),
    )
    mem.word_lists["room"] = WordList(
        name="room",
        version="v1",
        items=(
            ListItem(id="door", label="door", meaning="oewn-door", names=(("alias", "portal"),)),
            ListItem(id="ghost", label="ghost"),
        ),
        meanings={},
    )
    mem.word_records.extend(
        [
            WordRecord(
                word="cat",
                ipa="/kæt/",
                sounds=("k", "a", "t"),
                rhyme="æt",
                spellings=("c", "a", "t"),
                syllables=1,
                pictured=True,
                lists=(WordListEntry(list="room", id="cat", fields={"level": "1", "phase": "2", "age": "3"}),),
            ),
            WordRecord(
                word="bat",
                ipa="/bæt/",
                sounds=("b", "a", "t"),
                rhyme="æt",
                spellings=("b", "a", "t"),
                syllables=1,
                pictured=False,
                lists=(WordListEntry(list="room", id="bat", fields={"level": "2", "phase": "3", "age": "6"}),),
            ),
            WordRecord(
                word="cap",
                ipa="/kæp/",
                sounds=("k", "a", "p"),
                rhyme="æp",
                spellings=("c", "a", "p"),
                syllables=1,
                pictured=True,
                lists=(WordListEntry(list="room", id="cap", fields={"level": "1", "phase": "2", "age": "4"}),),
            ),
        ]
    )
    mem.word_link_map["cat"] = WordLinks(word="cat", rhymes=("bat",), same_start=("cap",), same_end=("bat",))

    with mem.serve() as url:
        client = TaxonomyClient(url)
        md = client.meaning("oewn-door")
        assert md.meaning.id == "oewn-door"
        assert md.above[0].id == "oewn-barrier"
        assert md.words == (("w1", "door"),)
        with pytest.raises(Rejected):
            client.meaning("missing")

        fetched_wl = client.word_list("room")
        assert fetched_wl.items[0].names == (("alias", "portal"),)

        gaps = client.world_gaps(word_list="room")
        assert gaps.checked == 2
        assert [g.name for g in gaps.gaps] == ["ghost"]
        with pytest.raises(Rejected):
            client.world_gaps(word_list="nope")

        assert [w.word for w in client.words(sound="k", where="start").items] == ["cat", "cap"]
        assert [w.word for w in client.words(sound="a", where="middle").items] == ["cat", "bat", "cap"]
        assert [w.word for w in client.words(sound="t", where="end").items] == ["cat", "bat"]
        assert [w.word for w in client.words(rhymes_with="cat").items] == ["bat"]
        assert [w.word for w in client.words(starts_like="cat").items] == ["cap"]
        assert [w.word for w in client.words(ends_like="cat").items] == ["bat"]
        assert [w.word for w in client.words(word_list="room", level=1, phase="2", max_age=4).items] == ["cat", "cap"]
        assert [w.word for w in client.words(pictured=False).items] == ["bat"]

        links = client.word_links("cat", pictured=True, max_age=4, limit=1)
        assert links.rhymes == ()
        assert links.same_start == ("cap",)


def test_contract_helpers_handle_callable_app_inheritance_and_param_kinds() -> None:
    class CallableApp:
        def __call__(self, scope: object, receive: object, send: object) -> None:
            raise AssertionError("ASGI __call__ should not be invoked")

        def openapi(self) -> dict[str, Any]:
            return {"openapi": "3.1.0", "paths": {"/api/v1/x": {"get": {}}}, "components": {"schemas": {}}}

    class OkClient:
        def x(self) -> None:
            pass

    assert_client_covers_openapi(CallableApp(), client_routes={("GET", "/api/v1/x"): "x"}, client_cls=OkClient)

    class BaseClient:
        def inherited(self, *, limit: int = 5) -> None:
            pass

    class SubClient(BaseClient):
        pass

    class EmptyDouble:
        pass

    with pytest.raises(AssertionError, match="missing method 'inherited'"):
        assert_test_double_matches_client(SubClient, EmptyDouble)

    class WrongKindDouble:
        def inherited(self, limit: int, /) -> None:
            pass

    with pytest.raises(AssertionError, match="do not match"):
        assert_test_double_matches_client(SubClient, WrongKindDouble)
