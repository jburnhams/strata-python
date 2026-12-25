"""Spoken turns over the open-answer marker (`strata.maths.spoken_answer@1`, MEP `spoken-answer`).

    params = SpokenAnswerParams(turns=[{"id": "t1", "say": "How many animals are there?",
                                        "rubric": {"prompt": "How many animals?", "mode": "accept", "input": "speech",
                                                   "accept": [{"value": "1", "synonyms": ["turtle"]}]}}])
    mark_turns(params, {"turns": [{"id": "t1", "input": "speech", "text": "one", "confidence": 0.9}]})

It adds turns, teacher confirmation and the privacy rules to `strata_python.rubric`; the marking rules are the rubric's.

- **Never wrong for not being heard**: silence, low confidence, a number that cannot be picked out, a skipped turn and
  a turn nobody could transcribe are `unsure`, `unscored` or `answered`, never `incorrect`.
- **Open talk never counts**: the part's `Verdict` is made from the closed turns only.
- **Private turns are never recorded**: a transcription job keeps its result, so the stimulus asks an adult to confirm
  them instead, and whatever a client sends for one is reduced to its status (`stored_turns`).
- **Speech goes through strata-models** (`strata_models_hear`); the audio is deleted as soon as it is transcribed.
"""

from __future__ import annotations

import math
import random
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text
from strata_python.maths._picture_family import literal
from strata_python.rubric import (
    Judge,
    RubricParams,
    Status,
    example_rows,
    heard_clearly,
    mark,
    may_ask_again,
    normalise,
)
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "Heard",
    "SpokenAnswerGenerator",
    "SpokenAnswerParams",
    "SpokenTurn",
    "TurnMark",
    "check_spoken",
    "mark_turns",
    "spoken_stimulus",
    "spoken_verdict",
    "stored_turns",
    "strata_models_hear",
]

# Above this, Whisper's own guess is that nobody spoke.
_NO_SPEECH = 0.6
_MAX_TEXT = 500
_MAX_DIGITS = 9
# Words that change the number beside them, or are one `normalise` does not turn into digits: picking the digits out
# from among them would mark a number the child did not say.
# Passed through `normalise` as a transcript is, which reads "minus" as the plural of "minu".
_NUMBER_PARTS = frozenset(
    normalise(
        "thirty forty fifty sixty seventy eighty ninety hundred thousand million billion dozen "
        "minus negative point half halve quarter"
    )
)
_NOBODY = re.compile(r"\b(nobody|no[ -]?one|none|nothing)\b", re.IGNORECASE)
_PROMPT = "Listen, then say your answer."


class SpokenTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=20)
    say: str = Field(min_length=1, max_length=200)
    rubric: RubricParams

    @property
    def private(self) -> bool:
        return self.rubric.private or self.rubric.mode == "private"

    @property
    def closed(self) -> bool:
        """Whether this turn can be right or wrong at all."""
        r = self.rubric
        if self.private or r.mode in ("open", "completion"):
            return False
        return r.mode != "accept" or bool(r.accept)


class SpokenAnswerParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: tuple[SpokenTurn, ...] = Field(min_length=1, max_length=20)
    speaker: Literal["pupil", "pair", "class"] = "pupil"
    capture: Literal["speech", "adult", "either"] = "either"
    scene: dict[str, Any] | None = None
    cover_after_s: int | None = Field(default=None, ge=3, le=60)
    choices_fallback: bool = False
    # A step can hold a pool of turns and ask a few of them, drawn each round, in the order written.
    turns_per_round: int | None = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def _check(self) -> SpokenAnswerParams:
        if len({t.id for t in self.turns}) != len(self.turns):
            raise ValueError("turn ids must be unique.")
        if self.speaker == "class":
            if any(t.rubric.mode != "completion" for t in self.turns):
                raise ValueError("a class speaker allows only completion turns.")
            if self.capture == "speech":
                raise ValueError("a class is confirmed by an adult, not transcribed.")
        if self.cover_after_s is not None and self.scene is None:
            raise ValueError("cover_after_s needs a scene to hide.")
        for t in self.turns:
            r = t.rubric
            if r.scene is not None:
                raise ValueError("the picture belongs to the part, not to a turn's rubric.")
            if r.mode != "completion" and r.input not in ("speech", "choice", "completion"):
                raise ValueError("a spoken turn takes speech, choice or completion input.")
            if r.mode == "constraint" and r.input == "choice":
                raise ValueError("a spoken constraint turn is said, not chosen.")
            if r.mode == "constraint" and (len(r.slots) != 1 or r.slots[0].type != "int"):
                raise ValueError("a spoken constraint turn takes one whole-number slot.")
            if r.mode == "constraint" and any("family" in c for c in r.constraints):
                raise ValueError("a spoken constraint turn cannot use a family.")
        return self


@dataclass(frozen=True)
class TurnMark:
    id: str
    status: Status
    marker: str = "none"
    reason: str | None = None
    feedback: str = ""


def spoken_stimulus(p: SpokenAnswerParams) -> dict[str, Any]:
    """What the device gets: the questions and how to answer them, never accepted values, constraints or rubrics."""
    turns: list[dict[str, Any]] = []
    for t in p.turns:
        r = t.rubric
        kind = "completion" if r.mode == "completion" or r.input == "completion" else r.input
        if t.private and kind == "speech":
            kind = "completion"
        turn: dict[str, Any] = {"id": t.id, "say": t.say, "input": kind}
        if t.private:
            turn["private"] = True
        # Choices are part of the question when it is a choice, and the second try when the turn is spoken.
        if r.choices and (kind == "choice" or (p.choices_fallback and kind == "speech" and r.mode == "accept")):
            turn["choices"] = list(r.choices)
            if r.mode == "accept" and r.need != "any":
                turn["multiple"] = True
        turns.append(turn)
    out: dict[str, Any] = {"kind": "spoken_answer", "turns": turns, "speaker": p.speaker, "capture": p.capture}
    if p.scene is not None:
        out["scene"] = p.scene
    if p.cover_after_s is not None:
        out["cover_after_s"] = p.cover_after_s
    return out


def _responses(response: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The latest entry for each turn id; anything malformed is as if the turn had not been answered."""
    raw = response.get("turns")
    out: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, list):
        for item in cast("list[object]", raw):
            if isinstance(item, Mapping):
                entry = cast("Mapping[str, Any]", item)
                if isinstance(entry.get("id"), str):
                    out[entry["id"]] = entry
    return out


def _one_number(text: str) -> int | None:
    """The only whole number in a transcript, or None when there is no saying which number was meant."""
    words = normalise(text)
    if any(w in _NUMBER_PARTS or w.startswith("-") for w in words):
        return None
    numbers = [w for w in words if any(c.isdigit() for c in w)]
    if len(numbers) != 1 or not numbers[0].isdigit() or len(numbers[0]) > _MAX_DIGITS:
        return None
    return int(numbers[0])


def _unsure(p: SpokenAnswerParams, t: SpokenTurn, entry: Mapping[str, Any]) -> TurnMark:
    if may_ask_again(entry.get("attempt")):
        return TurnMark(t.id, "unsure", reason="say_again", feedback="Say it again.")
    if p.choices_fallback and t.rubric.mode == "accept" and t.rubric.choices:
        return TurnMark(t.id, "unsure", reason="offer_choices", feedback="Choose an answer.")
    return TurnMark(t.id, "unsure", reason="ask_adult", feedback="Ask a grown-up.")


def _mark_turn(p: SpokenAnswerParams, t: SpokenTurn, entry: Mapping[str, Any] | None, judge: Judge | None) -> TurnMark:
    if entry is None:
        return TurnMark(t.id, "unscored")
    r = t.rubric
    kind = entry.get("input")
    if kind == "completion":
        # A pupil may say they did a physical task; only an adult may stand in for a transcription.
        # A class is confirmed by its adult: one pupil cannot answer for it.
        who = ("adult", "pupil") if r.mode == "completion" and p.speaker != "class" else ("adult",)
        done = entry.get("done") is True and entry.get("by") in who
        return TurnMark(t.id, "answered" if done else "unscored")
    if r.mode == "completion":
        return TurnMark(t.id, "unscored")
    # The turn says how it may be answered, not the client: any other shape would slip past the speech gate below.
    fallback = r.input == "speech" and p.choices_fallback and r.mode == "accept" and bool(r.choices)
    if t.closed:
        if not (kind == r.input or (kind == "choice" and fallback)):
            return TurnMark(t.id, "unscored")
        if kind == "choice" and not (isinstance(entry.get("selected"), list) and entry["selected"]):
            return TurnMark(t.id, "unscored")
    given = dict(entry)
    if kind == "speech":
        text = entry.get("text")
        text = text if isinstance(text, str) else ""
        confidence = entry.get("confidence")
        heard = bool(text.strip())
        if t.closed and not (heard and heard_clearly(confidence) and len(text) <= _MAX_TEXT):
            return _unsure(p, t, entry)
        if not heard:
            return TurnMark(t.id, "unscored")
        # "Nobody" is zero only where the authored answer is a count of zero.
        if any(normalise(a.value) == ["0"] for a in r.accept):
            text = _NOBODY.sub("zero", text)
        given["text"] = text
        if r.mode == "constraint":
            number = _one_number(text)
            if number is None:
                return _unsure(p, t, entry)
            given = {"rows": [{r.slots[0].id: number}], "attempt": entry.get("attempt")}
    if kind == "choice" and fallback:
        r = r.model_copy(update={"input": "choice"})
    result = mark(r, given, judge=judge)
    if not t.closed and result.status not in ("answered", "unscored"):
        return TurnMark(t.id, "unscored")
    return TurnMark(t.id, result.status, result.marker, result.reason, result.feedback)


def mark_turns(p: SpokenAnswerParams, response: Mapping[str, Any], *, judge: Judge | None = None) -> list[TurnMark]:
    """One mark for every turn of the part, in order. Each turn goes to `rubric.mark`."""
    entries = _responses(response)
    return [_mark_turn(p, t, entries.get(t.id), judge) for t in p.turns]


def stored_turns(
    p: SpokenAnswerParams, response: Mapping[str, Any], marks: list[TurnMark] | None = None
) -> list[dict[str, Any]]:
    """What may be kept: for a private turn only its status."""
    marks = marks if marks is not None else mark_turns(p, response)
    entries = _responses(response)
    out: list[dict[str, Any]] = []
    for t, m in zip(p.turns, marks, strict=True):
        if t.private:
            out.append({"id": t.id, "status": m.status})
            continue
        out.append({"id": t.id, "status": m.status, "marker": m.marker, "response": dict(entries.get(t.id, {}))})
    return out


def spoken_verdict(p: SpokenAnswerParams, marks: list[TurnMark]) -> Verdict:
    """The part as one `Verdict`, from its closed turns. `answered` and `review` are not wrong answers."""
    closed = [m for t, m in zip(p.turns, marks, strict=True) if t.closed]
    right = sum(m.status == "correct" for m in closed)
    wrong = sum(m.status in ("incorrect", "partial") for m in closed)
    if wrong:
        return Verdict(False, right / (right + wrong), "partial" if right else "not_accepted")
    # `answered` on a closed turn is completion, not a check: an adult stood in, or no judge read the explanation.
    if closed and right == len(closed):
        return Verdict(True, 1.0)
    # A closed turn nobody has judged yet leaves the part unfinished, however well the others went.
    pending = any(m.status in ("unsure", "unscored") for m in closed)
    if not pending and any(m.status == "answered" for m in marks):
        return Verdict(False, 0.0, "answered")
    return Verdict(False, 0.0, "review")


def check_spoken(p: SpokenAnswerParams, response: Mapping[str, Any], *, judge: Judge | None = None) -> Verdict:
    return spoken_verdict(p, mark_turns(p, response, judge=judge))


# ---------------------------------------------------------------- transcription


@dataclass(frozen=True)
class Heard:
    text: str
    confidence: float


def strata_models_hear(
    app: str, *, role: str = "transcribe-fast", model: str | None = None, timeout: float = 30.0
) -> Callable[[bytes], Heard | None]:
    """Transcribe one WAV take through strata-models; None when it cannot, so the app offers the adult button.

    Never call it for a private turn: the service keeps a job's result. The audio is deleted on return."""
    from strata_python.clients import models

    def hear(wav: bytes) -> Heard | None:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                take = Path(tmp) / "take.wav"
                take.write_bytes(wav)
                job = models.run(
                    role,
                    {"path": str(take.resolve()), "word_timestamps": True},
                    app,
                    priority="high",
                    model=model,
                    timeout=timeout,
                )
            found = models.Transcript.from_json(job)
        except (models.Unavailable, models.JobFailed, TimeoutError, KeyError, TypeError, ValueError):
            return None
        probabilities = [w.probability for s in found.segments for w in s.words if w.probability is not None]
        if not probabilities:
            probabilities = [math.exp(s.avg_logprob) for s in found.segments if s.avg_logprob is not None]
        # Whisper writes words over silence; a segment it calls probably not speech counts for nothing.
        quiet = bool(found.segments) and all((s.no_speech_prob or 0.0) > _NO_SPEECH for s in found.segments)
        if quiet or not found.text or not probabilities:
            return Heard("", 0.0)
        return Heard(found.text, min(1.0, sum(probabilities) / len(probabilities)))

    return hear


# ---------------------------------------------------------------- the family


def _example(t: SpokenTurn) -> dict[str, Any] | None:
    """A response that is surely right for a closed turn, or None when none can be made without a model."""
    r = t.rubric
    if r.mode == "constraint":
        rows = example_rows(r)
        if rows is None:
            return None
        return {"id": t.id, "input": "speech", "text": str(rows[0][r.slots[0].id]), "confidence": 1.0}
    if r.mode != "accept":
        return None
    needed = 1 if r.need == "any" else len(r.accept) if r.need == "all" else r.need.min
    values = [a.value for a in r.accept[:needed]]
    if len(values) != needed:
        return None
    if r.input == "choice":
        picked = [c for a in r.accept[:needed] for c in r.choices if c.lower() == a.value.lower()]
        return {"id": t.id, "input": "choice", "selected": picked} if len(picked) == needed else None
    if r.input != "speech":
        return None
    return {"id": t.id, "input": "speech", "text": ", ".join(values), "confidence": 1.0}


class SpokenAnswerGenerator:
    """Native generator for `strata.maths.spoken_answer@1`."""

    ref = "strata.maths.spoken_answer"
    version = 1

    def __init__(self, judge: Judge | None = None) -> None:
        self.judge = judge

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return SpokenAnswerParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return frozenset()

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        """One: the questions are authored, so every seed asks the same ones and verification must not want variety."""
        del params, data, step
        return 1

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        p = cast("SpokenAnswerParams", params)
        if p.turns_per_round is not None and p.turns_per_round < len(p.turns):
            asked = sorted(rng.sample(range(len(p.turns)), p.turns_per_round))
            p = p.model_copy(update={"turns": tuple(p.turns[i] for i in asked)})
        prompt = format_text(wording.prompt, literal(_PROMPT), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=None,
            stimulus=spoken_stimulus(p),
            key={"params": p.model_dump(mode="json", by_alias=True)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_spoken(SpokenAnswerParams.model_validate(key["params"]), response, judge=self.judge)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = SpokenAnswerParams.model_validate(key["params"])
        closed = [t for t in p.turns if t.closed]
        examples = [e for t in closed if (e := _example(t)) is not None]
        valid = ({"turns": examples},) if closed and len(examples) == len(closed) else ()
        return SampleResponses(valid=valid, invalid=({}, {"turns": "x"}), neutral=({"turns": []},))

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        turns = cast("list[Mapping[str, Any]]", built.stimulus.get("turns", []))
        if any({"accept", "constraints", "rubric", "reject"} & set(t) for t in turns):
            issues.append("Stimulus leaks the answer.")
        p = SpokenAnswerParams.model_validate(key["params"])
        for sample in self.sample_responses(built, key).valid:
            if not check_spoken(p, sample).correct:
                issues.append("The example answer is not accepted.")
        return issues
