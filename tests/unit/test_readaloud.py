"""strata_python.readaloud: the header, sentences and codec a story and a lesson share."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from strata_python import readaloud, stories
from strata_python.readaloud import ReadAloudError, ReadAloudText, Sentence, WordTiming


@dataclass(frozen=True)
class Claim:
    """One true statement and where it comes from."""

    id: str
    text: str
    source: str | None = None


@dataclass(frozen=True)
class Note(ReadAloudText):
    """A second kind of read-aloud text, standing in for a lesson: the shared header plus its own unit."""

    claims: tuple[Claim, ...] = ()


def _note(**over: Any) -> Note:
    base: dict[str, Any] = {
        "id": "n1",
        "title": "Seeds",
        "level": "early",
        "sentences": (Sentence("s1", "A seed needs water."), Sentence("s2", "A seed needs light.")),
        "claims": (Claim("c1", "needs water", "ref-a"),),
    }
    return Note(**{**base, **over})


def test_a_story_is_a_read_aloud_text_and_keeps_its_error_class():
    assert issubclass(stories.Story, ReadAloudText)
    assert stories.StoryError is ReadAloudError
    assert stories.Sentence is Sentence
    assert stories.WordTiming is WordTiming


def test_another_kind_of_text_round_trips_through_the_same_codec():
    note = _note(tags=("plants",), status="reviewed")
    data = readaloud.encode(note)
    assert data["claims"] == [{"id": "c1", "text": "needs water", "source": "ref-a"}]
    assert "language" not in data  # defaults are left out, as in a story pack
    assert readaloud.decode(Note, data, "note") == note
    props = readaloud.type_schema(Note)["properties"]
    assert {"id", "sentences", "status", "claims"} <= set(props)
    assert props["status"] == {"enum": ["draft", "reviewed", "approved"]}


def test_the_codec_names_where_a_text_is_wrong():
    data = readaloud.encode(_note())
    with pytest.raises(ReadAloudError, match=r"note\.claims\[0\]: unknown field 'cite'"):
        readaloud.decode(Note, {**data, "claims": [{"id": "c1", "text": "x", "cite": 1}]}, "note")
    with pytest.raises(ReadAloudError, match=r"note\.status: 'done' is not one of"):
        readaloud.decode(Note, {**data, "status": "done"}, "note")
    with pytest.raises(ReadAloudError, match=r"note: missing 'title'"):
        readaloud.decode(Note, {k: v for k, v in data.items() if k != "title"}, "note")


def test_text_problems_are_the_same_for_every_kind_of_text():
    assert readaloud.text_problems(_note()) == []
    assert readaloud.text_problems(_note(sentences=()), "lesson") == ["a lesson needs at least one sentence"]
    twice = _note(sentences=(Sentence("s1", "a"), Sentence("s1", "b")))
    assert readaloud.text_problems(twice) == ["sentence id 's1' is used more than once"]
    late = Sentence("s1", "a b", words=(WordTiming("a", 0.5, 0.9), WordTiming("b", 0.2, 0.4)))
    assert readaloud.text_problems(_note(sentences=(late,))) == ["sentence 's1': word 'b' has times out of order"]
    assert readaloud.dupes(["a", "b", "a", "c", "c"]) == ["a", "c"]


def test_pack_files_read_json_and_toml_and_refuse_the_rest(tmp_path: Path):
    readaloud.write_pack_file({"version": 1, "notes": []}, tmp_path / "p.json")
    assert readaloud.read_pack_file(tmp_path / "p.json") == {"version": 1, "notes": []}
    (tmp_path / "p.toml").write_text("version = 1\nnotes = []\n", encoding="utf-8")
    assert readaloud.read_pack_file(tmp_path / "p.toml") == {"version": 1, "notes": []}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / "bad.toml").write_text("= =", encoding="utf-8")
    for bad, kind in (("bad.json", "JSON"), ("bad.toml", "TOML")):
        with pytest.raises(ReadAloudError, match=f"not valid {kind}"):
            readaloud.read_pack_file(tmp_path / bad)
    with pytest.raises(ReadAloudError, match=r"a pack is a \.json or \.toml file"):
        readaloud.read_pack_file(tmp_path / "p.yaml")
    with pytest.raises(ReadAloudError, match=r"packs are written as \.json"):
        readaloud.write_pack_file({}, tmp_path / "p.toml")


def test_a_union_of_two_types_takes_the_first_that_fits_and_names_the_field_when_none_do():
    @dataclass(frozen=True)
    class Pair:
        v: int | str | None = None

    assert readaloud.decode(Pair, {"v": "a"}, "p") == Pair("a")
    assert readaloud.decode(Pair, {"v": 3}, "p") == Pair(3)
    assert readaloud.decode(Pair, {}, "p") == Pair(None)
    with pytest.raises(ReadAloudError, match=r"p\.v"):
        readaloud.decode(Pair, {"v": [1]}, "p")


def test_a_pack_file_whose_top_level_is_not_an_object_is_refused(tmp_path: Path):
    f = tmp_path / "p.json"
    f.write_text("[]", encoding="utf-8")
    with pytest.raises(ReadAloudError, match="object at the top level"):
        readaloud.read_pack_file(f)


@dataclass
class _Box:
    v: int


def test_a_toml_path_is_refused_before_the_pack_is_checked(tmp_path: Path):
    """A bad path is reported even when the pack also has problems, so the checks run in the documented order."""
    seen: list[object] = []

    def reload(data: object) -> None:
        seen.append(data)
        raise ReadAloudError("the pack has problems")

    with pytest.raises(ReadAloudError, match=r"\.json"):
        readaloud.dump_pack_checked(_Box(1), tmp_path / "p.toml", reload=reload)
    assert seen == []
    with pytest.raises(ReadAloudError, match="the pack has problems"):
        readaloud.dump_pack_checked(_Box(1), tmp_path / "p.json", reload=reload)
    assert not (tmp_path / "p.json").exists()


def test_a_union_schema_allows_null_only_when_the_union_does():
    assert readaloud.type_schema(int | str) == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert {"type": "null"} in readaloud.type_schema(int | str | None)["anyOf"]


def test_status_is_still_importable_from_the_stories_model():
    from strata_python.stories import model

    assert model.Status is readaloud.Status
