"""strata_python.stories.build: real WAVs and a real ClipStore in tmp_path; the speak and transcribe roles through the
real client against the shared stand-in strata-models (`fake_models`, real HTTP); the queue handler on a real SQLite
database."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import MetaData, create_engine

from strata_python.clients.models import Provenance
from strata_python.speech import ClipStore
from strata_python.stories import Sentence, Story, WordTiming, dump_pack, load_pack
from strata_python.stories.build import JOB_KIND, build_handler, build_story, lead_and_last
from strata_python.stories.model import Pack, problems
from strata_python.tasks.queue import Queue, jobs_table
from strata_python.testing import FakeModels, sine_wav

RATE = 24_000
TEXT = ["Mo has a red hat.", "The hat is on the mat."]


def story() -> Story:
    return Story("hat", "A hat", "early", tuple(Sentence(f"s{i}", t) for i, t in enumerate(TEXT, 1)))


class Engine:
    """The speak role in the test: a 1 s WAV per line, its pitch from the line so two lines are two files."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.calls: list[str] = []
        self.fail: set[str] = set()

    def __call__(self, line: str, params: Mapping[str, Any], model: str | None) -> tuple[dict[str, Any], Provenance]:
        self.calls.append(line)
        if line in self.fail:
            raise RuntimeError("the voice refused it")
        p = self.tmp_path / f"{abs(hash(line))}.wav"
        p.write_bytes(sine_wav(1.0, rate=RATE, hz=200 + sum(map(ord, line)) % 700))
        return {"path": str(p), "voice": params["voice"]}, Provenance("kokoro", None, "h1", 1)


class Ear:
    """The transcribe role in the test: says what was asked for, one word per equal slice of the clip, unless told
    otherwise; remembers what it heard."""

    def __init__(self) -> None:
        self.heard: list[str] = []
        self.said: dict[str, list[tuple[str, float, float]]] = {}
        self.fail = False

    def __call__(self, path: str) -> Sequence[tuple[str, float, float]]:
        self.heard.append(path)
        if self.fail:
            raise RuntimeError("the service is down")
        return self.said.get(Path(path).name) or [("x", 0.0, 0.5)]

    def knows(self, store: ClipStore, line: str, *words: str) -> None:
        clip = store.clip(line)
        assert clip is not None
        step = clip.seconds / len(words)
        self.said[clip.name] = [(w, round(i * step, 3), round((i + 1) * step, 3)) for i, w in enumerate(words)]


def run(tmp_path: Path, **kw: Any) -> tuple[Any, ClipStore, Engine, Ear]:
    store, engine, ear = ClipStore(tmp_path / "voice"), Engine(tmp_path), Ear()
    # a first pass makes the clips so the ear can be told what each one says
    first = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=1.0)
    assert first.ok
    for line in TEXT:
        ear.knows(store, line, *line.rstrip(".").split())
    ear.heard.clear()
    return first, store, engine, ear


def test_a_story_is_said_and_its_words_timed(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear)
    assert done.ok
    assert done.built == ["s1", "s2"]
    first = done.story.sentences[0]
    clip = store.clip(TEXT[0])
    assert clip is not None
    assert first.clips == (clip.name,)
    assert [w.word for w in first.words] == ["Mo", "has", "a", "red", "hat"]
    assert first.words[0].start == 0.0
    assert first.words[-1].end == pytest.approx(1.0)
    assert not problems(done.story)


def test_a_second_run_makes_and_hears_nothing(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear)
    made, heard = len(engine.calls), len(ear.heard)
    again = build_story(done.story, store, app="t", voice="v", speak=engine, transcribe=ear)
    assert again.kept == ["s1", "s2"]
    assert again.built == []
    assert (len(engine.calls), len(ear.heard)) == (made, heard)
    assert again.story == done.story
    forced = build_story(done.story, store, app="t", voice="v", speak=engine, transcribe=ear, force=True)
    assert forced.built == ["s1", "s2"]
    assert len(ear.heard) == heard + 2


def test_another_voice_remakes_the_clip_but_hears_the_same_bytes_once(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear)
    other = build_story(done.story, store, app="t", voice="w", speak=engine, transcribe=ear, max_wer=1.0)
    # the same bytes (the engine's pitch ignores the voice) keep their name, so nothing is heard again
    assert other.kept == ["s1", "s2"]
    assert len(engine.calls) == 4  # but the clips were made again, in the new voice


def test_a_misheard_sentence_is_reported_and_left_unbuilt(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    ear.knows(store, TEXT[0], "Mo", "has", "a", "red", "cat")
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=0.1)
    assert list(done.failed) == ["s1"]
    assert "hat" in done.failed["s1"]
    assert done.built == ["s2"]
    bad = done.story.sentences[0]
    assert bad.clips == ()  # not kept as if it were fine
    assert bad.words == ()
    assert done.story.sentences[1].words
    ok = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=0.3)
    assert ok.ok  # one of five words: within a looser limit


@pytest.mark.parametrize(
    ("words", "why"),
    [
        ([("Mo", 0.5, 0.2)], "out of order"),
        ([("Mo", 0.0, 0.5), ("has", 0.1, 0.6)], "before the word before it ends"),
        ([("Mo", 0.0, 2.0)], "past the end"),
        ([("Mo", float("nan"), 0.5)], "out of order"),
        ([("Mo", 0.0, float("inf"))], "out of order"),
    ],
)
def test_timings_that_cannot_be_true_are_refused(
    tmp_path: Path, words: list[tuple[str, float, float]], why: str
) -> None:
    _, store, engine, ear = run(tmp_path)
    clip = store.clip(TEXT[0])
    assert clip is not None
    ear.said[clip.name] = words
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=1.0)
    assert why in done.failed["s1"]


def test_a_little_overlap_is_trimmed_not_refused(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    clip = store.clip(TEXT[0])
    assert clip is not None
    ear.said[clip.name] = [
        ("Mo", 0.0, 0.4),
        ("has", 0.35, 0.7),
        ("a", 0.7, 0.8),
        ("red", 0.8, 0.95),
        ("hat", 0.95, 1.05),
    ]
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear)
    words = done.story.sentences[0].words
    assert words[1].start == 0.4  # trimmed to where the word before ended
    assert words[-1].end == 1.0  # and the end to the clip's
    assert all(a.end <= b.start for a, b in itertools.pairwise(words))


def test_a_clip_that_could_not_be_made_or_heard_is_reported(tmp_path: Path) -> None:
    store, engine, ear = ClipStore(tmp_path / "voice"), Engine(tmp_path), Ear()
    engine.fail.add(TEXT[1])
    lines: list[str] = []
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=1.0, say=lines.append)
    assert "the voice refused it" in done.failed["s2"]
    assert done.built == ["s1"]
    assert any(ln.startswith("FAILED s2") for ln in lines)
    engine.fail.clear()
    ear.fail = True
    again = build_story(done.story, store, app="t", voice="v", speak=engine, transcribe=ear, max_wer=1.0)
    assert "could not be transcribed: the service is down" in again.failed["s2"]
    assert again.kept == ["s1"]


def test_a_line_may_be_two_clips_timed_end_to_end(tmp_path: Path) -> None:
    store, engine, ear = ClipStore(tmp_path / "voice"), Engine(tmp_path), Ear()
    assert lead_and_last("Mo has a red hat.") == ["Mo has a red", "hat."]
    assert lead_and_last("Hat.") == ["Hat."]
    build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear, split=lead_and_last, max_wer=1.0)
    ear.knows(store, "Mo has a red", "Mo", "has", "a", "red")
    ear.knows(store, "hat.", "hat")
    ear.knows(store, "The hat is on the", "The", "hat", "is", "on", "the")
    ear.knows(store, "mat.", "mat")
    done = build_story(
        story(), store, app="t", voice="v", speak=engine, transcribe=ear, split=lead_and_last, force=True
    )
    assert done.ok
    s = done.story.sentences[0]
    assert len(s.clips) == 2
    assert s.words[-1] == WordTiming("hat", 1.0, 2.0)  # the second clip starts where the first one's 1 s ends
    assert [w.word for w in s.words] == ["Mo", "has", "a", "red", "hat"]


def test_roles_run_on_strata_models(fake_models: FakeModels, tmp_path: Path) -> None:
    wav = tmp_path / "say.wav"
    wav.write_bytes(sine_wav(1.0, rate=RATE))
    fake_models.results["speak"] = lambda params: {"path": str(wav), "voice": params["voice"], "seconds": 1.0}
    fake_models.results["transcribe"] = lambda params: {
        "language": "en",
        "duration": 1.0,
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": " Mo has a red hat.",
                "words": [
                    {"start": i * 0.2, "end": (i + 1) * 0.2, "word": f" {w}"}
                    for i, w in enumerate(["Mo", "has", "a", "red", "hat."])
                ],
            }
        ],
    }
    one = Story("hat", "A hat", "early", (Sentence("s1", "Mo has a red hat."),))
    done = build_story(one, ClipStore(tmp_path / "voice"), app="myapp", voice="bf_emma", params={"language": "en-gb"})
    assert done.ok
    assert [w.word for w in done.story.sentences[0].words] == ["Mo", "has", "a", "red", "hat."]
    roles = [j["role"] for j in fake_models.jobs]
    assert roles == ["speak", "transcribe"]
    heard = fake_models.jobs[1]["params"]
    assert heard["word_timestamps"] is True
    assert heard["language"] == "en-gb"


def test_the_built_story_survives_the_pack_file(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    done = build_story(story(), store, app="t", voice="v", speak=engine, transcribe=ear)
    path = tmp_path / "pack.json"
    dump_pack(Pack(stories=(done.story,)), path)
    assert load_pack(path).stories[0] == done.story


def test_the_queue_handler_builds_one_story_per_job(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    engine_db = create_engine(f"sqlite:///{tmp_path / 'q.db'}")
    meta = MetaData()
    table = jobs_table(meta)
    meta.create_all(engine_db)
    kept: dict[str, Story] = {"hat": story()}
    handler = build_handler(kept.__getitem__, lambda s: kept.__setitem__(s.id, s), store,
                            app="t", voice="v", speak=engine, transcribe=ear)  # fmt: skip
    queue = Queue(engine_db, table)
    queue.enqueue(JOB_KIND, {"story": "hat"}, domain="story:hat", dedupe=True)
    job = queue.step({JOB_KIND: handler})
    assert job is not None
    row = queue.get(job.id)
    assert row is not None
    assert row.state == "done"
    assert row.result == {"story": "hat", "built": ["s1", "s2"], "kept": [], "failed": {}}
    assert kept["hat"].sentences[0].words
    queue.enqueue(JOB_KIND, {"story": "hat"})
    again = queue.step({JOB_KIND: handler})
    assert again is not None
    done = queue.get(again.id)
    assert done is not None
    assert done.result["kept"] == ["s1", "s2"]


def test_a_service_error_is_saved_with_what_built_and_then_raised_for_a_retry(tmp_path: Path) -> None:
    _, store, engine, ear = run(tmp_path)
    engine_db = create_engine(f"sqlite:///{tmp_path / 'q2.db'}")
    meta = MetaData()
    table = jobs_table(meta)
    meta.create_all(engine_db)
    kept: dict[str, Story] = {"hat": story()}
    ear.said[store.clip(TEXT[0]).name] = [("cat", 0.0, 0.5)]  # type: ignore[union-attr]  # misheard: content, not a retry
    handler = build_handler(kept.__getitem__, lambda s: kept.__setitem__(s.id, s), store,
                            app="t", voice="v", speak=engine, transcribe=ear)  # fmt: skip
    queue = Queue(engine_db, table, retries=1)
    queue.enqueue(JOB_KIND, {"story": "hat"})
    job = queue.step({JOB_KIND: handler})
    assert job is not None
    row = queue.get(job.id)
    assert row is not None
    assert row.state == "done"  # s1 misheard (in the result), s2 built
    assert row.result["failed"].keys() == {"s1"}
    assert kept["hat"].sentences[1].words
    assert kept["hat"].sentences[0].words == ()  # the failure is saved too
    ear.fail = True
    kept["hat"] = story()
    queue.enqueue(JOB_KIND, {"story": "hat"})
    bad = queue.step({JOB_KIND: handler})
    assert bad is not None
    again = queue.get(bad.id)
    assert again is not None
    assert again.state != "done"  # raised: the queue's retry rules apply
    assert again.error is not None
    assert "could not be built" in again.error
