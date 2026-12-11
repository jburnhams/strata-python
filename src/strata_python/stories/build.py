"""Say a story: each sentence is made into a clip by strata-models' `speak` role, then `transcribe`d with word times,
so the app can highlight a word as it is read, cut a clip at a word, and check what was said.

    from strata_python.speech import ClipStore
    from strata_python.stories.build import build_story

    store = ClipStore(os.path.join(SETTINGS.home(), "voice"))
    done = build_story(story, store, app="myapp", voice="bf_emma", params={"language": "en-gb", "seed": 0})
    done.story            # the story with `Sentence.clips` and `Sentence.words` filled in, for the sentences that built
    done.failed           # sentence id -> why it did not: nothing is kept for those, so none is half-built

How it decides, and why:
- **Clips are `speech`'s**: one line per clip in a `ClipStore`, named by content, so asking again for the same text
  and voice makes nothing (`speech.build`'s rule: pass `now`, the speak role's settings, and a clip from another model
  or settings is remade too; `params` and `model` alone are not compared), and a person's recording of a line stands
  over a made one.
- **A sentence is built when its clips are what the story already holds and it has words**: a second run transcribes
  nothing it has transcribed; `force` redoes all.
- **Two clips for a line that ends in a word of its own** (a noun a picture is matched to): `split(text)` returns the
  parts (`lead_and_last` is the usual one); the words are timed on the parts end to end, the later part starting where
  the earlier one's clip ends.
- **What was heard must be what was meant**: the transcript is compared to the sentence with `wer.word_errors` and a
  sentence over `max_wer` is reported with the words missed. Timings are checked too (in order, inside the clip, a
  little overlap between neighbours trimmed, more refused). A failing sentence is reported in `failed` and left
  without clips or words, never kept as if it were fine.

`build_handler` is the same as a `tasks.queue` job handler (the [db] extra), one job per story.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from strata_python import speech, wer
from strata_python.clients import models
from strata_python.speech import ClipStore, Speak
from strata_python.stories.model import Sentence, Story, WordTiming

if TYPE_CHECKING:
    from strata_python.tasks.queue import Job

__all__ = [
    "JOB_KIND",
    "BuildResult",
    "Transcribe",
    "build_handler",
    "build_story",
    "lead_and_last",
    "transcribe_with_models",
]

JOB_KIND = "stories.build"
OVERLAP_S = 0.1  # how far a word may start before the one before it ends (or end past the clip) and be trimmed


class Transcribe(Protocol):
    """How `build_story` hears a clip: `transcribe_with_models(app)` by default; a test or a script with its own
    engine passes another. Gets the WAV's path and returns the words in order as (text, start, end)."""

    def __call__(self, path: str) -> Sequence[tuple[str, float, float]]: ...


def transcribe_with_models(
    app: str, *, role: str = "transcribe", model: str | None = None, language: str | None = None
) -> Transcribe:
    """`build_story`'s default: strata-models' `transcribe` role with word timestamps."""

    def hear(path: str) -> list[tuple[str, float, float]]:
        params: dict[str, Any] = {"word_timestamps": True}
        if language:
            params["language"] = language
        got = models.Transcript.from_json(models.transcribe(path, app, role=role, model=model, **params))
        return [(w.word.strip(), w.start, w.end) for s in got.segments for w in s.words]

    return hear


def lead_and_last(text: str) -> list[str]:
    """A line cut before its last word: ["Mo has a red", "hat."], so the word a picture is matched to is a clip of its
    own. A line of one word stays one."""
    head, sep, last = text.strip().rpartition(" ")
    return [head, last] if sep and head else [text.strip()]


@dataclass
class BuildResult:
    """What `build_story` did."""

    story: Story
    built: list[str] = field(default_factory=lambda: [])  # sentence ids made or remade, and heard
    kept: list[str] = field(default_factory=lambda: [])  # sentence ids already built from the same clips
    failed: dict[str, str] = field(default_factory=lambda: {})  # sentence id -> why
    errors: set[str] = field(
        default_factory=lambda: set()
    )  # failed ids where a call raised (the service), not the content

    @property
    def ok(self) -> bool:
        return not self.failed


def _timeline(
    heard: Sequence[Sequence[tuple[str, float, float]]], lengths: Sequence[float]
) -> tuple[list[WordTiming], str | None]:
    """The words of each clip on one timeline, or why they cannot be (None for the reason when they can)."""
    out: list[WordTiming] = []
    offset = 0.0
    for words, seconds in zip(heard, lengths, strict=True):
        prev = 0.0
        for text, start, end in words:
            if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end < start:
                return [], f"word {text!r} has times out of order ({start:g} to {end:g})"
            if start < prev - OVERLAP_S:
                return [], f"word {text!r} starts at {start:g} s, before the word before it ends ({prev:g} s)"
            if end > seconds + OVERLAP_S:
                return [], f"word {text!r} ends at {end:g} s, past the end of its {seconds:g} s clip"
            start = max(start, prev)
            end = min(max(end, start), seconds)
            out.append(WordTiming(text, round(offset + start, 3), round(offset + end, 3)))
            prev = end
        offset += seconds
    return out, None


def build_story(
    story: Story,
    store: ClipStore,
    *,
    app: str,
    voice: str,
    params: Mapping[str, Any] | None = None,
    model: str | None = None,
    split: Callable[[str], Sequence[str]] | None = None,
    max_wer: float = 0.15,
    force: bool = False,
    now: models.RoleSettings | None = None,
    speak: Speak | None = None,
    transcribe: Transcribe | None = None,
    say: Callable[[str], None] | None = None,
) -> BuildResult:
    """Make and hear the clips of every sentence of `story`, and return it with `clips` and `words` filled in.

    `voice`, `params`, `model`, `now`, `speak` and `say` are `speech.build`'s. `split(text)` gives the lines a
    sentence is made as (default: one); `max_wer` is the share of the sentence's words that may be misheard before it
    is reported instead of kept (0.15 forgives one word of seven); `transcribe` hears a clip (default: the
    `transcribe` role through `transcribe_with_models`)."""
    hear = transcribe or transcribe_with_models(app, language=(params or {}).get("language"))
    parts = {s.id: list(split(s.text) if split else [s.text]) for s in story.sentences}
    lines = list(dict.fromkeys(p for ps in parts.values() for p in ps))
    made = speech.build(store, lines, app=app, voice=voice, params=params, model=model, force=force, now=now,
                        speak=speak, say=say)  # fmt: skip
    out = BuildResult(story)
    sentences: list[Sentence] = []
    for s in story.sentences:
        sentences.append(_one(s, parts[s.id], store, made.failed, hear, max_wer, force, out, say))
    out.story = replace(story, sentences=tuple(sentences))
    return out


def _one(
    s: Sentence,
    lines: Sequence[str],
    store: ClipStore,
    failed: Mapping[str, str],
    hear: Transcribe,
    max_wer: float,
    force: bool,
    out: BuildResult,
    say: Callable[[str], None] | None,
) -> Sentence:
    def fail(why: str, *, error: bool = False) -> Sentence:
        out.failed[s.id] = why
        if error:
            out.errors.add(s.id)
        if say is not None:
            say(f"FAILED {s.id}: {why}")
        return replace(s, clips=(), words=())

    bad = [f"{ln!r}: {failed[ln]}" for ln in lines if ln in failed]
    if bad:
        return fail("no clip for " + "; ".join(bad), error=True)
    clips = [store.clip(ln) for ln in lines]
    if any(c is None for c in clips):
        return fail("a line was not made (the app skipped it)")
    made = [c for c in clips if c is not None]
    names = tuple(c.name for c in made)
    if not force and s.words and s.clips == names:
        out.kept.append(s.id)
        return s
    try:
        heard = [list(hear(str(store.root / c.file))) for c in made]
    except Exception as e:  # one sentence's failure must not lose the others: it is reported, not swallowed
        return fail(f"could not be transcribed: {e or type(e).__name__}", error=True)
    words, why = _timeline(heard, [c.seconds for c in made])
    if why is not None:
        return fail(why)
    errors = wer.word_errors(s.text, " ".join(w.word for w in words))
    if errors.wer > max_wer:
        missed = ", ".join(errors.missed) or "none left out"
        return fail(
            f"heard as {' '.join(w.word for w in words)!r}: {errors.wer:.0%} of the words differ (missed: {missed})"
        )
    out.built.append(s.id)
    return replace(s, clips=names, words=tuple(words))


def build_handler(
    load: Callable[[str], Story],
    save: Callable[[Story], None],
    store: ClipStore,
    **options: Any,
) -> Callable[[Job], dict[str, Any]]:
    """A `tasks.queue` handler for `JOB_KIND`: the job's options name the story (`{"story": id}`); it is loaded,
    built with `options` (`build_story`'s: `app`, `voice`, ...) and saved with what built, and the result lists the
    sentences built, kept and failed. A misheard line or bad timing is in the result, so the job is not retried for
    it; a call that failed (the service is down, a voice refused a line) is saved with what built and then raised, so the
    queue retries by its rules.

        QUEUE.enqueue(JOB_KIND, {"story": "the-cat"}, domain="story:the-cat", dedupe=True, resources=["gpu"])
        Worker(QUEUE, {JOB_KIND: build_handler(load, save, store, app="myapp", voice="bf_emma")})"""

    def handle(job: Job) -> dict[str, Any]:
        sid = str(job.options["story"])
        story = load(sid)
        done = build_story(story, store, **options)
        if done.built or done.failed:  # a failed rebuild clears the sentence's stale clips and words: keep that too
            save(done.story)
        if done.errors:  # a call raised (the service is down, a voice refused): what built is saved, the queue retries
            why = "; ".join(f"{i}: {done.failed[i]}" for i in sorted(done.errors))
            raise RuntimeError(f"{len(done.errors)} sentence(s) of {sid!r} could not be built: {why}")
        return {"story": sid, "built": done.built, "kept": done.kept, "failed": done.failed}

    return handle
