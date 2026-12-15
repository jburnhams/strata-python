"""The story model: loading the worked example, round trips, the schema, and each way a story can be wrong."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from strata_python.stories import (
    ROUND_KINDS,
    Choice,
    Entity,
    Pack,
    Question,
    Relation,
    Sentence,
    Story,
    StoryError,
    Support,
    WordTiming,
    change_words,
    dump_pack,
    json_schema,
    load_pack,
    pack_from_dict,
    pack_to_dict,
    problems,
    pronoun_forms,
    support,
    supports,
    validate,
)

EXAMPLE = Path(__file__).parents[1] / "utils" / "stories" / "hat-reception.json"


def example() -> dict[str, Any]:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def story() -> Story:
    return load_pack(EXAMPLE).stories[0]


def test_example_pack_loads_and_round_trips(tmp_path: Path) -> None:
    pack = load_pack(EXAMPLE)
    assert pack.stories[0].title == "The Red Hat"
    assert pack.stories[0].entities[1].article == "the"  # a default
    out = tmp_path / "again.json"
    dump_pack(pack, out)
    assert load_pack(out) == pack
    assert "article" not in json.loads(out.read_text())["stories"][0]["entities"][1]  # defaults are left out
    assert pack_from_dict(pack_to_dict(pack)) == pack


def test_a_characters_pronoun_survives_the_pack_and_is_in_the_schema() -> None:
    pack = pack_to_dict(load_pack(EXAMPLE))
    pack["stories"][0]["entities"][0]["pronoun"] = "she"
    pack["stories"][0]["entities"][0]["species"] = "hen"
    loaded = pack_from_dict(pack)
    assert loaded.stories[0].entities[0].pronoun == "she"
    assert loaded.stories[0].entities[0].species == "hen"
    assert pronoun_forms("she") == ("she", "her", "her")
    assert pronoun_forms("he")[2] == "his"
    assert pronoun_forms("they") == ("they", "them", "their")
    assert pack_to_dict(loaded)["stories"][0]["entities"][0]["pronoun"] == "she"
    assert "pronoun" in json.dumps(json_schema())
    assert "species" in json.dumps(json_schema())


def test_toml_pack(tmp_path: Path) -> None:
    f = tmp_path / "p.toml"
    f.write_text(
        'version = 1\n[[stories]]\nid = "t"\ntitle = "T"\nlevel = "early"\n'
        '[[stories.sentences]]\nid = "s1"\ntext = "It is."\n[[stories.sentences.words]]\n'
        'word = "It"\nstart = 0\nend = 0.2\n',
        encoding="utf-8",
    )
    pack = load_pack(f)
    assert pack.stories[0].sentences[0].words == (WordTiming("It", 0.0, 0.2),)  # an int read as a float


def test_bad_files(tmp_path: Path) -> None:
    (tmp_path / "x.yaml").write_text("a: 1")
    with pytest.raises(StoryError, match="a pack is a"):
        load_pack(tmp_path / "x.yaml")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(StoryError, match="not valid JSON"):
        load_pack(tmp_path / "bad.json")
    (tmp_path / "bad.toml").write_text("a =")
    with pytest.raises(StoryError, match="not valid TOML"):
        load_pack(tmp_path / "bad.toml")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d["stories"][0].update(colour="x"), r"pack\.stories\[0\]: unknown field 'colour'"),
        (lambda d: d["stories"][0].pop("title"), "missing 'title'"),
        (lambda d: d["stories"][0].update(status="done"), r"stories\[0\]\.status: 'done' is not one of"),
        (lambda d: d["stories"][0]["sentences"][0].update(text=3), r"sentences\[0\]\.text: expected text"),
        (lambda d: d["stories"][0]["sentences"].append(1), r"sentences\[4\]: expected an object"),
        (lambda d: d["stories"][0].update(stops="s1"), "expected a list"),
        (lambda d: d["stories"][0]["quantities"][0].update(value=True), "expected a number"),
        (lambda d: d.update(version=1.5), "expected a whole number"),
        (lambda d: d.update(version=True), "expected a whole number"),
        (lambda d: d.update(version=2), "pack.version: 2 is not a version"),
        (lambda d: d["stories"][0]["quantities"][0].update(value=float("nan")), "expected a finite number"),
        (lambda d: d["stories"][0]["seeds"][0].update(sounds_checked="yes"), "expected true or false"),
        (lambda d: d["stories"].append(d["stories"][0]), "story id 'hat-reception' is used more than once"),
    ],
)
def test_decoding_errors_name_the_place(edit: Any, message: str) -> None:
    data = example()
    edit(data)
    with pytest.raises(StoryError, match=message):
        pack_from_dict(data)


def test_pack_must_be_an_object() -> None:
    with pytest.raises(StoryError, match="expected an object"):
        pack_from_dict([])  # type: ignore[arg-type]


def replaced(**changes: Any) -> Story:
    return dataclasses.replace(story(), **changes)


def test_sound_story_has_no_problems() -> None:
    assert problems(story()) == []
    assert validate(story()) == story()


def test_ids_must_be_unique_and_resolve() -> None:
    s = story()
    got = problems(replaced(sentences=(*s.sentences, s.sentences[0]), stops=("nope",)))
    assert "sentence id 's1' is used more than once" in got
    assert "stops: no sentence 'nope'" in got
    ev = dataclasses.replace(s.events[0], actor="ghost", sentence="s9")
    got = problems(replaced(events=(ev, *s.events[1:])))
    assert "event 'e1' actor: no entity 'ghost'" in got
    assert "event 'e1': no sentence 's9'" in got
    fact = dataclasses.replace(s.facts[0], evidence=("s9",))
    assert "fact 'f-colour' evidence: no sentence 's9'" in problems(replaced(facts=(fact, s.facts[1])))
    qty = dataclasses.replace(s.quantities[0], entity="ghost", of="ghost2")
    assert len(problems(replaced(quantities=(qty,)))) == 2
    assert problems(replaced(seeds=(dataclasses.replace(s.seeds[0], fact="zzz"),))) == ["seed: no fact 'zzz'"]


def test_relations_by_kind() -> None:
    s = story()
    cause, feeling = s.relations
    assert "relation 'r1' a: no event 'mo'" in problems(
        replaced(relations=(dataclasses.replace(cause, a="mo"), feeling))
    )
    assert "relation 'r2': a feeling needs its word in detail" in problems(
        replaced(relations=(cause, dataclasses.replace(feeling, detail=None)))
    )
    bad = dataclasses.replace(feeling, b="mo")
    assert "relation 'r2' b: no event 'mo'" in problems(replaced(relations=(cause, bad)))
    fix = dataclasses.replace(cause, id="r4", kind="fix")
    assert problems(replaced(relations=(cause, fix))) == []
    assert "relation 'r4' b: no event 'x'" in problems(replaced(relations=(dataclasses.replace(fix, b="x"),)))
    assert "relation 'r4': a problem cannot be its own fix" in problems(
        replaced(relations=(dataclasses.replace(fix, b=fix.a),))
    )
    change = dataclasses.replace(feeling, id="r5", kind="change", detail="cold>warm")
    assert problems(replaced(relations=(cause, change))) == []
    for detail in (None, "cold", "cold>", ">warm", "cold>COLD", "cold>warm>hot"):
        got = problems(replaced(relations=(cause, dataclasses.replace(change, detail=detail))))
        assert "relation 'r5': a change needs \"before>after\", two different words, in detail" in got, detail
    assert change_words(" cold > warm ") == ("cold", "warm")
    pos = dataclasses.replace(cause, id="r3", kind="position", a="hat", b="mo", detail="on")
    assert problems(replaced(relations=(pos,))) == []
    assert problems(replaced(relations=(dataclasses.replace(pos, b="x"),))) == ["relation 'r3' b: no entity 'x'"]


def test_question_keys() -> None:
    s = story()
    detail, seq = s.questions

    def q(question: Question, **c: Any) -> list[str]:
        return problems(replaced(questions=(dataclasses.replace(question, **c),)))

    assert q(detail, key=("zz",)) == ["question 'qu1': key 'zz' is not among the choices"]
    assert q(detail, key=("a", "b")) == ["question 'qu1': a detail question has exactly one key"]
    assert q(detail, choices=(Choice("a", "red"), Choice("a", "blue"))) == [
        "question 'qu1': choice id 'a' is used more than once"
    ]
    assert q(seq, key=("x",)) == ["question 'qu2': a sequence key must order every card exactly once"]
    assert q(seq, key=("y", "x")) == []
    assert q(detail, evidence=("s9",)) == ["question 'qu1' evidence: no sentence 's9'"]


def test_words_times_and_slots_and_empty() -> None:
    s = story()
    late = Sentence("s1", "Mo has a red hat.", words=(WordTiming("Mo", 0.5, 0.6), WordTiming("has", 0.1, 0.2)))
    assert "sentence 's1': word 'has' has times out of order" in problems(replaced(sentences=(late, *s.sentences[1:])))
    backwards = Sentence("s1", "x", words=(WordTiming("x", 0.4, 0.1),))
    assert problems(replaced(sentences=(backwards, *s.sentences[1:])))
    slotted = Sentence("s1", "{pet} has a hat.")
    assert "slot {pet} in '{pet} has a hat.' has no entity with that slot" in problems(
        replaced(sentences=(slotted, *s.sentences[1:]))
    )
    hero = Sentence("s1", "{hero} has a hat.")
    assert problems(replaced(sentences=(hero, *s.sentences[1:]))) == []
    assert "a story needs at least one sentence" in problems(replaced(sentences=()))


def test_validate_counts_the_rest() -> None:
    with pytest.raises(StoryError, match=r"story 'hat-reception': .* \(and 1 more\)"):
        validate(replaced(stops=("a", "b")))
    with pytest.raises(StoryError, match=r"^story 'hat-reception': stops: no sentence 'a'$"):
        validate(replaced(stops=("a",)))


def test_support_row() -> None:
    row = support(story())
    assert row == {
        "detail": True, "gap": False, "order": True, "scene": False, "feelings": True, "cause": True,
        "maths": True, "retell": True, "timed": False, "reskin": True,
    }  # fmt: skip
    bare = Story("b", "B", "early", (Sentence("s1", "It is."),))
    assert not any(support(bare).values())
    timed = Story("b", "B", "early", (Sentence("s1", "It", words=(WordTiming("It", 0, 1),)),))
    assert support(timed)["timed"]


def test_schema_describes_the_pack() -> None:
    schema = json_schema()
    assert schema["required"] == ["stories"]
    story_schema = schema["properties"]["stories"]["items"]
    assert story_schema["required"] == ["id", "title", "level", "sentences"]
    assert story_schema["properties"]["status"] == {"enum": ["draft", "reviewed", "approved"]}
    assert story_schema["properties"]["theme"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert story_schema["additionalProperties"] is False
    word = story_schema["properties"]["sentences"]["items"]["properties"]["words"]["items"]["properties"]
    assert word["start"] == {"type": "number"}
    assert json.loads(json.dumps(schema)) == schema  # plain JSON
    assert Pack(stories=()).version == 1


def test_null_reads_as_the_missing_optional() -> None:
    data = example()
    data["stories"][0]["theme"] = None
    assert pack_from_dict(data).stories[0].theme is None


def test_quantity_position_slot_and_dump_rules(tmp_path: Path) -> None:
    s = story()
    share = dataclasses.replace(s.quantities[0], kind="share")
    assert problems(replaced(quantities=(share,))) == ["quantity 'q1': a share needs `of`, the thing it is set against"]
    pos = dataclasses.replace(s.relations[0], id="r3", kind="position", a="hat", b="mo")
    assert problems(replaced(relations=(pos,))) == ["relation 'r3': a position needs its preposition in detail"]
    q = dataclasses.replace(s.questions[0], prompt="Where is {pet}?")
    assert any("slot {pet}" in p for p in problems(replaced(questions=(q, s.questions[1]))))
    with pytest.raises(StoryError, match=r"packs are written as \.json"):
        dump_pack(load_pack(EXAMPLE), tmp_path / "p.toml")


def test_problems_refuse_non_finite_numbers() -> None:
    s = story()
    nan = float("nan")
    assert problems(replaced(quantities=(dataclasses.replace(s.quantities[0], value=nan),))) == [
        "story.quantities[0].value: expected a finite number"
    ]
    bad = Sentence("s1", "x", words=(WordTiming("x", 0.0, float("inf")),))
    assert problems(replaced(sentences=(bad, *s.sentences[1:]))) == [
        "story.sentences[0].words[0].end: expected a finite number"
    ]


def test_problems_agree_with_dump_and_more_validity_rules() -> None:
    s = story()
    bogus = dataclasses.replace(s.relations[0], kind="bogus")  # type: ignore[arg-type]
    assert any("kind" in p for p in problems(replaced(relations=(bogus, s.relations[1]))))
    assert any("status" in p for p in problems(replaced(status="done")))  # type: ignore[arg-type]
    empty = dataclasses.replace(s.questions[1], choices=(), key=())
    assert problems(replaced(questions=(s.questions[0], empty))) == ["question 'qu2': a question needs choices"]
    early = Sentence("s1", "x", words=(WordTiming("x", -0.5, 0.1),))
    assert problems(replaced(sentences=(early, *s.sentences[1:]))) == ["sentence 's1': word 'x' has times out of order"]


def test_big_integers_and_the_schema_version() -> None:
    data = example()
    data["stories"][0]["quantities"][0]["value"] = 10**400
    with pytest.raises(StoryError, match="expected a finite number"):
        pack_from_dict(data)
    assert json_schema()["properties"]["version"] == {"const": 1}


def test_a_wrong_type_is_a_problem_not_a_crash() -> None:
    s = story()
    wrong = dataclasses.replace(s, entities=(None,))  # type: ignore[arg-type]
    assert problems(wrong) == ["story.entities[0]: expected an object"]


def test_package_reexports_the_checks_and_the_model() -> None:
    """Every 0.7.4 import (`from strata_python.stories import code_checks`) still works beside the model."""
    import strata_python.stories as pkg
    from strata_python.stories import checks, model

    old = [
        n
        for n in dir(checks)
        if not n.startswith("_") and getattr(getattr(checks, n), "__module__", "") == checks.__name__
    ]
    old += ["DEFAULT_SCORING", "SCAFFOLD", "AMERICAN", "Json", "Source"]  # no __module__ of their own
    for name in [*old, *model.__all__]:
        assert getattr(pkg, name) is getattr(checks if hasattr(checks, name) else model, name), name
        assert name in pkg.__all__, name


def test_supports_names_what_a_round_is_missing() -> None:
    full = story()
    for kind in ROUND_KINDS:
        assert supports(full, kind).ok == support(full)[kind]
    bare = Story("b", "B", "early", (Sentence("s1", "It is."),))
    assert supports(bare, "gap") == Support(
        False, "needs a gap question with the right word, marked as the key, and two wrong ones"
    )
    assert all(supports(bare, k).reason for k in ROUND_KINDS)
    with pytest.raises(ValueError, match="unknown round kind"):
        supports(full, "nope")


def test_each_round_needs_its_structure_not_just_a_label() -> None:
    base = story()
    two = Question("q9", "gap", "missing-word", "The hat blank.", (Choice("a", "x"), Choice("b", "y")), ("a",))
    three = dataclasses.replace(two, choices=(*two.choices, Choice("c", "z")))
    assert not supports(dataclasses.replace(base, questions=(two,)), "gap").ok  # the word and only one wrong one
    assert supports(dataclasses.replace(base, questions=(three,)), "gap").ok
    one_moment = tuple(dataclasses.replace(e, sentence="s1") for e in base.events)
    assert not supports(dataclasses.replace(base, events=one_moment, questions=()), "order").ok  # no distinct time
    dangling = tuple(dataclasses.replace(r, a="nowhere") if r.kind == "cause" else r for r in base.relations)
    assert not supports(dataclasses.replace(base, relations=dangling), "cause").ok
    stray = tuple(dataclasses.replace(x, entity="nobody") for x in base.quantities)
    assert not supports(dataclasses.replace(base, quantities=stray), "maths").ok


def test_a_question_needs_a_key_that_names_its_choices_and_a_relation_needs_its_ends() -> None:
    base = story()
    three = Question(
        "q9", "gap", "missing-word", "The hat blank.", (Choice("a", "x"), Choice("b", "y"), Choice("c", "z")), ("a",)
    )
    assert supports(dataclasses.replace(base, questions=(three,)), "gap").ok
    for key in ((), ("zzz",), ("a", "b")):
        keyless = dataclasses.replace(three, key=key)
        assert not supports(dataclasses.replace(base, questions=(keyless,)), "gap").ok
    assert supports(base, "feelings").ok
    assert not supports(base, "scene").ok  # the fixture has no position or contains relation
    lost = tuple(dataclasses.replace(r, a="nobody") if r.kind == "feeling" else r for r in base.relations)
    assert not supports(dataclasses.replace(base, relations=lost), "feelings").ok
    where = Relation("r9", "position", "hat", "table", "on")
    ents = (*base.entities, Entity("hat", "object", "hat"), Entity("table", "object", "table"))
    scene = dataclasses.replace(base, entities=ents, relations=(*base.relations, where))
    assert supports(scene, "scene").ok
    no_word = dataclasses.replace(where, detail=None)
    assert not supports(dataclasses.replace(scene, relations=(no_word,)), "scene").ok
    off = dataclasses.replace(where, b="nowhere")
    assert not supports(dataclasses.replace(scene, relations=(off,)), "scene").ok
