"""Client for the strata-models service: run a model by role, or hold the GPU for your own kernels. Standard library
only. It replaces the `strata_models_client` package that apps installed from a path or a git URL; the names and
behaviour are the same, plus typed result shapes.

    from strata_python.clients import models as sm

    sm.faces("/x.jpg", app="bright-horizons")                    # the service's JSON, as before
    page = sm.OcrPage.from_json(sm.ocr("/p.png", app="strata-scan"))   # typed: page.lines[0].words[0].box
    with sm.gpu_lease("strata-stills", vram_gb=4): ...

One shortcut per role the service runs (`ROLES`), each with its result shape:

    faces            Faces            face_kind        FaceKinds        ocr              OcrPage
    transcribe(-fast) Transcript      speak            Speech           denoise_audio    CleanAudio
    audio_quality    AudioQuality     generate_image   GeneratedImage   embed            Embeddings
    enhance_video    EnhancedVideo    shot_boundaries  Shots            speaker_embeddings SpeakerEmbeddings
    face_tracks      FaceTracks       diarize          Diarization      music_analysis   MusicAnalysis
    ask (vision-language, text, write, judge-text, judge-vision, judge-audio)  Answer
    embed_text (text-embed)  TextEmbeddings
    write_story / judge_story / edit_story (the roles write-story, judge-story, edit-story), run_story (the best-of-N loop over them)
    chat / chat_submit (chat, /v1/chat/completions)  ChatAnswer

The service URL is STRATA_MODELS_URL (default http://127.0.0.1:8366). Inputs are file paths: the service runs on the
same machine. strata-models tests this module against its real API in its own integration suite; this repo tests it
against a stand-in service over real HTTP.

The result shapes read what the service sends and keep all of it in `raw`, so a field the service adds later is
there before this module learns its name. A field the service leaves out (a face without `pose` when `fields` did not
ask for it) is None or empty, never an error.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from strata_python import client
from strata_python.mix import Analysis

if TYPE_CHECKING:
    from strata_python.stories import BestOfN

_log = logging.getLogger(__name__)
Json = dict[str, Any]
Priority = Literal["high", "normal", "low"]
POLL_S = 30  # one long-poll request waits this long at most
DEFAULT_URL = "http://127.0.0.1:8366"


class Unavailable(client.Unavailable):
    """The service is not running (or not reachable). A `strata_python.client.Unavailable`, so an app's
    `web.add_error_handlers` answers it as 503 like any other service outage."""


class JobFailed(RuntimeError):
    """The service ran the job and it failed (or refused it); `.job` is the job row when the service sent one."""

    def __init__(self, msg: str, job: Json | None = None) -> None:
        super().__init__(msg)
        self.job = job


def url() -> str:
    return os.environ.get("STRATA_MODELS_URL", DEFAULT_URL).rstrip("/")


def _call(
    method: str,
    path: str,
    body: object = None,
    timeout: float = POLL_S + 15,
    *,
    headers: Mapping[str, str] | None = None,
    base_url: str | None = None,
) -> Json:
    target = url() if base_url is None else base_url.rstrip("/")
    data = None if body is None else json.dumps(body).encode()
    hdrs: dict[str, str] = {"Content-Type": "application/json"} if data else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(  # noqa: S310 - the URL is the service's, from STRATA_MODELS_URL
        target + path, data=data, method=method, headers=hdrs
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return cast("Json", json.load(r))
    except urllib.error.HTTPError as e:
        try:
            d = cast("Json", json.load(e))
        except ValueError:
            d = {}
        if e.code in (400, 404, 422):
            raise JobFailed(str(d.get("detail") or e), d.get("job")) from None
        raise Unavailable(f"strata-models answered {e.code}: {d.get('detail') or e.reason}") from None
    except (urllib.error.URLError, OSError) as e:
        raise Unavailable(f"strata-models is not reachable at {target}: {e}") from None


def request(
    method: str,
    path: str,
    body: object = None,
    timeout: float = POLL_S + 15,
    *,
    headers: Mapping[str, str] | None = None,
    base_url: str | None = None,
) -> Json:
    """One call to any of the service's endpoints (`clients.faces` uses it for the face store), with this module's
    errors: `Unavailable` when it is down, `JobFailed` for a 400, 404 or 422 with the service's `detail`."""
    return _call(method, path, body, timeout, headers=headers, base_url=base_url)


def put_eval_dataset(
    name: str,
    items: Sequence[Mapping[str, Any]],
    *,
    description: str = "",
    base_url: str | None = None,
    timeout: float = POLL_S + 15,
) -> Json:
    """Upsert a versioned eval dataset in `strata-models` (`PUT /api/evals/datasets/{name}`)."""
    quoted = urllib.parse.quote(name, safe="")
    return _call(
        "PUT",
        f"/api/evals/datasets/{quoted}",
        {"description": description, "items": [dict(it) for it in items]},
        timeout=timeout,
        base_url=base_url,
    )


def put_eval_spec(
    name: str,
    spec: Mapping[str, Any],
    *,
    base_url: str | None = None,
    timeout: float = POLL_S + 15,
) -> Json:
    """Create or update an eval experiment spec in `strata-models` (`PUT /api/evals/{name}/spec`)."""
    quoted = urllib.parse.quote(name, safe="")
    return _call("PUT", f"/api/evals/{quoted}/spec", dict(spec), timeout=timeout, base_url=base_url)


def put_eval_outputs(
    name: str,
    candidate: str,
    records: Sequence[Mapping[str, Any]],
    *,
    base_url: str | None = None,
    timeout: float = POLL_S + 15,
) -> Json:
    """Upsert externally computed candidate outputs (`PUT /api/evals/{name}/outputs/{candidate}`)."""
    q_name = urllib.parse.quote(name, safe="")
    q_cand = urllib.parse.quote(candidate, safe="")
    return _call(
        "PUT",
        f"/api/evals/{q_name}/outputs/{q_cand}",
        {"records": [dict(r) for r in records]},
        timeout=timeout,
        base_url=base_url,
    )


def run_eval(
    name: str,
    *,
    candidate: str | None = None,
    limit: int | None = None,
    base_url: str | None = None,
    timeout: float = POLL_S + 15,
) -> Json:
    """Start or resume an eval run on `strata-models` (`POST /api/evals/{name}/run`)."""
    q_name = urllib.parse.quote(name, safe="")
    params: dict[str, str] = {}
    if candidate is not None:
        params["candidate"] = candidate
    if limit is not None:
        params["limit"] = str(limit)
    qs = f"?{urllib.parse.urlencode(params)}" if params else ""
    return _call("POST", f"/api/evals/{q_name}/run{qs}", timeout=timeout, base_url=base_url)


def get_eval(name: str, *, base_url: str | None = None, timeout: float = POLL_S + 15) -> Json:
    """Fetch the paired statistical analysis for an eval (`GET /api/evals/{name}`)."""
    quoted = urllib.parse.quote(name, safe="")
    return _call("GET", f"/api/evals/{quoted}", timeout=timeout, base_url=base_url)


def get_eval_report(name: str, *, base_url: str | None = None, timeout: float = POLL_S + 15) -> str:
    """Fetch the Markdown write-up for an eval (`GET /api/evals/{name}/report`)."""
    target = url() if base_url is None else base_url.rstrip("/")
    quoted = urllib.parse.quote(name, safe="")
    req = urllib.request.Request(f"{target}/api/evals/{quoted}/report", method="GET")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return cast("bytes", r.read()).decode("utf8")
    except urllib.error.HTTPError as e:
        try:
            d = cast("Json", json.load(e))
        except ValueError:
            d = {}
        if e.code in (400, 404, 422):
            raise JobFailed(str(d.get("detail") or e), d.get("job")) from None
        raise Unavailable(f"strata-models answered {e.code}: {d.get('detail') or e.reason}") from None
    except (urllib.error.URLError, OSError) as e:
        raise Unavailable(f"strata-models is not reachable at {target}: {e}") from None


def available(timeout: float = 2.0) -> bool:
    """Is the service running?"""
    try:
        return bool(_call("GET", "/api/health", timeout=timeout).get("ok"))
    except (Unavailable, JobFailed):
        return False


def submit(
    role: str,
    params: Mapping[str, Any] | None,
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> Json:
    """Queue one job and return its row at once (poll with `wait`). `options` changes the model's load options (a
    variant loaded apart: evals). A `high` job (someone is waiting on it) goes to the service's single-job endpoint;
    normal and low work is queued in bulk, as a call of one: the service takes nothing else. An app with many jobs
    should call `submit_many` instead, since only a bulk call of 20 or more gets the batch price."""
    opts = dict(options) if options is not None else None
    if priority == "high":
        return _call(
            "POST",
            "/api/jobs",
            {"role": role, "params": dict(params or {}), "app": app, "model": model, "options": opts},
        )
    (job_id,) = submit_many(role, [params or {}], app, priority, model, options)
    return _call("GET", f"/api/jobs/{job_id}")


def submit_many(
    role: str,
    items: Sequence[Mapping[str, Any] | None],
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    options: Mapping[str, Any] | None = None,
    batch: bool | None = None,
    *,
    keys: Sequence[str] | None = None,
    base_url: str | None = None,
) -> list[int]:
    """Queue one job per params in `items` in a single call (POST /api/jobs/bulk); returns their ids, in order (wait on
    each with `wait`). On a Claude model a call of 20 or more goes through its batch API, half the price and answered
    within 24 hours, so wait accordingly; `batch=True` batches however few, `batch=False` never. Nothing is queued
    when the role or model is refused.

    `keys` names each item (1 to 200 characters, distinct): the same app and name again returns the job already queued,
    whatever became of it. A caller that may stop before it records the ids uses it so as not to queue the work twice. A
    service from before the field ignores it."""
    body = {
        "role": role, "items": [dict(p or {}) for p in items], "app": app, "priority": priority, "model": model,
        "options": dict(options) if options is not None else None, "batch": batch,
        **({"keys": list(keys)} if keys is not None else {}),
    }  # fmt: skip
    return [int(i) for i in cast("list[Any]", _call("POST", "/api/jobs/bulk", body, base_url=base_url)["ids"])]


def run_many(
    role: str,
    items: Sequence[Mapping[str, Any] | None],
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    options: Mapping[str, Any] | None = None,
    batch: bool | None = None,
    timeout: float | None = None,
) -> list[Json | JobFailed]:
    """`submit_many`, then each job's result in order; a job that failed gives its `JobFailed` in its place, so one
    bad item does not lose the rest. `timeout` is per job (a batch can take up to 24 hours)."""
    out: list[Json | JobFailed] = []
    for job_id in submit_many(role, items, app, priority, model, options, batch):
        try:
            out.append(wait(job_id, timeout))
        except JobFailed as e:
            out.append(e)
    return out


def poll(job_id: int, *, base_url: str | None = None, timeout: float = POLL_S + 15) -> Json | None:
    """Non-blocking check on one job (`GET /api/jobs/{job_id}?wait=0`): returns its result dict once `done`, `None`
    while `queued` or `running`, and raises `JobFailed` if it failed or was cancelled. For a resumable worker that
    parks on a batch job instead of holding a thread in `wait`."""
    j = _call("GET", f"/api/jobs/{int(job_id)}?wait=0", timeout=timeout, base_url=base_url)
    status = str(j.get("status") or "")
    if status in ("queued", "running"):
        return None
    if status == "done":
        result = j.get("result")
        if not isinstance(result, dict):
            raise JobFailed(f"job {job_id} finished without a dict result", j)
        return cast("Json", result)
    raise JobFailed(str(j.get("error") or f"job {job_id} was {status}"), j)


def wait_job(job_id: int) -> Json:
    """The job's row once it has finished (done, failed or cancelled), with result, error and timings; never raises
    for a failed job."""
    while True:
        j = _call("GET", f"/api/jobs/{int(job_id)}?wait={POLL_S}")
        if j["status"] not in ("queued", "running"):
            return j


def wait(job_id: int, timeout: float | None = None) -> Json:
    """The job's result once it is done; raises JobFailed if it failed or was cancelled, TimeoutError after
    `timeout` seconds."""
    end = None if timeout is None else time.monotonic() + timeout
    while True:
        step = POLL_S if end is None else max(min(POLL_S, end - time.monotonic()), 0)
        j = _call("GET", f"/api/jobs/{int(job_id)}?wait={step:.1f}")
        if j["status"] == "done":
            return cast("Json", j["result"])
        if j["status"] in ("failed", "cancelled"):
            raise JobFailed(j.get("error") or f"job {job_id} was {j['status']}", j)
        if end is not None and time.monotonic() >= end:
            raise TimeoutError(f"job {job_id} is still {j['status']}")


def run(
    role: str,
    params: Mapping[str, Any] | None,
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> Json:
    """Run a model job and return its result (queued behind the GPU's other work; priority `high` goes ahead of
    `normal` (the default), which goes ahead of `low`)."""
    return wait(int(submit(role, params, app, priority, model)["id"]), timeout)


@dataclass(frozen=True)
class Provenance:
    """What a run job's output was made with, from its row: the model key, its load options as the job ran (the
    service's models.toml options merged with the job's own) and `settings_hash`, which changes when the model's
    runtime, file or options do even under the same key. Key a cache on (model, settings_hash). The options and hash
    are None on rows from a service older than the one that records them."""

    model: str | None
    options: Json | None
    settings_hash: str | None
    job_id: int

    @classmethod
    def from_job(cls, job: Json) -> Provenance:
        options = job.get("options")
        return cls(
            _opt_str(job, "model"), cast("Json", options) if isinstance(options, dict) else None,
            _opt_str(job, "settings_hash"), int(job["id"]),
        )  # fmt: skip


def run_with_provenance(
    role: str,
    params: Mapping[str, Any] | None,
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> tuple[Json, Provenance]:
    """`run`, plus what the result was made with (`Provenance`): for an app that stores each result with its model
    and settings, and keys its cache on them."""
    job_id = int(submit(role, params, app, priority, model)["id"])
    result = wait(job_id, timeout)
    return result, Provenance.from_job(_call("GET", f"/api/jobs/{job_id}"))


ROLES = (
    "faces",
    "face-judge",
    "face-kind",
    "face-restore-blind",
    "face-restore-ref",
    "transcribe",
    "transcribe-fast",
    "ocr",
    "speak",
    "denoise-audio",
    "separate-audio",
    "separate-speech",
    "audio-quality",
    "music-analysis",
    "speaker-embedding",
    "image-generate",
    "image-embed",
    "video-enhance",
    "shot-boundaries",
    "face-tracks",
    "diarize",
    "vision-language",
    "text",
    "write",
    "text-embed",
    "chat",
    "judge-text",
    "judge-vision",
    "judge-audio",
)
"""The roles the service runs (each has a shortcut here; `ask` covers the language-model ones). `models.toml` also
lists sound-events, detect-people, upscale, denoise and nsfw, but no runtime serves them yet: apps
still load those models themselves. `run(role, params, app)` reaches any role, including one added after this list."""


def faces(path: str | None, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Faces in one image (`Faces.from_json`): params max_side, det_thresh, fields. Several images: path=None and
    `paths=[...]`, giving {'images': [...]}, one `Faces` each."""
    if path is not None:
        params["path"] = os.path.abspath(path)
    if "paths" in params:
        params["paths"] = [os.path.abspath(p) for p in params["paths"]]
    return run("faces", params, app, priority=priority, model=model)


def transcribe(
    path: str,
    app: str,
    role: str = "transcribe",
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """Whisper on an audio or video file (`Transcript.from_json`): params language, task, word_timestamps,
    vad_filter, beam_size, initial_prompt, clip=(start, end)."""
    params["path"] = os.path.abspath(path)
    if "clip" in params:
        params["clip"] = list(params["clip"])
    return run(role, params, app, priority=priority, model=model)


def ocr(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Printed text from a page picture (role `ocr`, `OcrPage.from_json`): params lang ('eng', 'eng+fra'), psm
    (Tesseract's page segmentation), dpi, clean (steps that clean the page first, such as "flatten,sharpen"; boxes are
    then in the cleaned picture's pixels), pdf (a .pdf path to write as well: the picture with its text searchable)."""
    params["path"] = os.path.abspath(path)
    if params.get("pdf"):
        params["pdf"] = os.path.abspath(params["pdf"])
    return run("ocr", params, app, priority=priority, model=model)


def speak(text: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Speech from text (role `speak`, `Speech.from_json`): params voice (a preset name, or a reference recording's
    path for the cloning models), speed, instruct, language, seed. The WAV at `path` is the service's copy: copy it if
    it must last."""
    if params.get("voice") and os.path.exists(str(params["voice"])):
        params["voice"] = os.path.abspath(params["voice"])
    return run("speak", {**params, "text": text}, app, priority=priority, model=model)


def _abs(params: dict[str, Any], *keys: str) -> None:
    """Make the file paths under `keys` absolute (one path or a list): the service resolves them from its own folder."""
    for k in keys:
        v = params.get(k)
        if isinstance(v, str) and v:
            params[k] = os.path.abspath(v)
        elif isinstance(v, list | tuple):
            params[k] = [os.path.abspath(str(x)) for x in cast("Sequence[Any]", v)]


ASK_ROLES = ("vision-language", "text", "judge-text", "judge-vision", "judge-audio")


def encode_image_block(media_type: str, data: bytes) -> Json:
    """An OpenAI-style `image_url` content block from raw bytes, for multimodal `chat` messages."""
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


def _chat_payload(
    messages: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
    system: str | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
) -> Json:
    msgs: list[Json] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(dict(m) for m in messages)
    body: Json = {"messages": msgs}
    if model:
        body["model"] = model
    if tools:
        body["tools"] = [dict(t) for t in tools]
    if tool_choice is not None:
        body["tool_choice"] = dict(tool_choice) if isinstance(tool_choice, Mapping) else tool_choice
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


def chat(
    messages: Sequence[Mapping[str, Any]],
    app: str,
    *,
    model: str | None = None,
    system: str | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    priority: Priority = "high",
    run_id: int | None = None,
    timeout: float = 300.0,
    base_url: str | None = None,
) -> Json:
    """Synchronous multi-turn chat (`POST /v1/chat/completions`, `ChatAnswer.from_json`): supports vision content
    blocks, tool definitions and `tool_choice`. `reasoning_effort` (low, medium, high) is how hard the model thinks; left
    out it is the model's own. Use `chat_submit` + `poll` (or `wait`) for normal/low priority work
    that can ride Claude's batch API."""
    hdrs: dict[str, str] = {"X-Strata-App": app, "X-Strata-Priority": priority}
    if run_id is not None:
        hdrs["X-Strata-Run-Id"] = str(run_id)
    body = _chat_payload(
        messages, model=model, system=system, tools=tools, tool_choice=tool_choice, max_tokens=max_tokens
    )
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return _call("POST", "/v1/chat/completions", body, timeout=timeout, headers=hdrs, base_url=base_url)


def chat_submit(
    messages: Sequence[Mapping[str, Any]],
    app: str,
    *,
    model: str | None = None,
    system: str | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    priority: Priority = "normal",
    batch: bool | None = None,
    key: str | None = None,
    base_url: str | None = None,
) -> int:
    """Queue one multi-turn chat turn on role `chat` via `POST /api/jobs/bulk` and return its job id; check with
    `poll(job_id)` or wait with `wait(job_id)` and parse with `ChatAnswer.from_json`. `key`: as `submit_many`'s `keys`."""
    item = _chat_payload(
        messages, model=model, system=system, tools=tools, tool_choice=tool_choice, max_tokens=max_tokens
    )
    if reasoning_effort:
        item["effort"] = (
            reasoning_effort  # a job's params name it `effort`; only the OpenAI shape says reasoning_effort
        )
    (job_id,) = submit_many(
        "chat",
        [item],
        app,
        priority=priority,
        model=model,
        batch=batch,
        keys=None if key is None else [key],
        base_url=base_url,
    )
    return job_id


def ask(
    prompt: str | None,
    app: str,
    role: str = "vision-language",
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """A language model (`Answer.from_json`), local or cloud, by role: `vision-language` (questions about pictures),
    `text` (text in, text out), and the evals' judges `judge-text`, `judge-vision`, `judge-audio`. params: image /
    images, audio / audios (paths), preset + context (a prompt kept in the service; then `prompt` may be None),
    system or system_preset, schema (a JSON schema the answer must follow; its parsed answer is `json`), max_tokens,
    temperature, seed, think, effort (cloud models)."""
    if prompt is not None:
        params["prompt"] = prompt
    _abs(params, "image", "images", "audio", "audios")
    return run(role, params, app, priority=priority, model=model)


# The story roles and the preset each runs: strata-models has a role per step (`write-story`, `judge-story`,
# `edit-story`), and a preset names the prompt and the JSON schema of the answer (the judge runs v5, which beat v1 on three models in its evals; write and edit stay v1; see
# its docs/stories.md). The three calls take 3500 tokens, as its evals do.
STORY_ROLES: dict[str, tuple[str, str]] = {
    "write": ("write-story", "story-write-v1"),
    "judge": ("judge-story", "story-judge-v5"),
    "edit": ("edit-story", "story-edit-v1"),
    "describe": ("describe-story", "story-structure-v2"),
}
STORY_MAX_TOKENS = 3500
STORY_DESCRIBE_MAX_TOKENS = (
    6000  # a reading lists every entity, event and fact, so it is longer than any other story answer
)


def _story_answer(
    kind: str,
    context: Json,
    app: str,
    priority: Priority,
    model: str | None,
    timeout: float | None,
    max_tokens: int = STORY_MAX_TOKENS,
) -> Json | None:
    """One story-role call: the answer's parsed JSON object, or None when the call failed or the model's reply was
    not a JSON object (so a loop treats it as a failed call, never a pass). A failure is logged, not hidden."""
    role, preset = STORY_ROLES[kind]
    try:
        answer = Answer.from_json(
            run(
                role,
                {"preset": preset, "context": context, "max_tokens": max_tokens},
                app,
                priority=priority,
                model=model,
                timeout=timeout,
            )
        )
    except (JobFailed, Unavailable, TimeoutError) as e:
        _log.warning("%s call failed: %s", preset, e)
        return None
    parsed = answer.json
    if parsed is None:
        with contextlib.suppress(ValueError):
            parsed = json.loads(answer.text)
    if not isinstance(parsed, dict) or not parsed:  # an empty object would read as a judged pass, so it is no answer
        _log.warning("%s answered something that is not a non-empty JSON object", preset)
        return None
    return cast(Json, parsed)


def write_story(
    spec: Mapping[str, Any],
    app: str,
    *,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> Json | None:
    """A first draft from the spec (preset `write-story`): the story as `{title, paragraphs, questions}`, or None
    when the call failed. The spec itself is the context (hidden fields, names starting with `_`, are not sent)."""
    from strata_python.stories import public_spec

    return _story_answer("write", public_spec(spec), app, priority, model, timeout)


def judge_story(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    app: str,
    *,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> Json | None:
    """A judge's reading of the story (preset `judge-story`), blind: it gets the numbered story and the questions
    without their keys or evidence. None when the call failed."""
    from strata_python.stories import blind_context

    return _story_answer("judge", blind_context(spec, story), app, priority, model, timeout)


def edit_story(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    issues: Sequence[Mapping[str, Any]],
    weakest: Sequence[str],
    app: str,
    *,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> Json | None:
    """An edit (preset `edit-story`): exact replacements that cure `issues` and lift the `weakest` score
    categories, for `stories.apply_patch`. None when the call failed."""
    from strata_python.stories import edit_context

    return _story_answer("edit", edit_context(spec, story, issues, weakest), app, priority, model, timeout)


def describe_story(
    story: Mapping[str, Any],
    app: str,
    *,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> Json | None:
    """A reading of a finished story's structure (preset `story-structure-v2`, role `describe-story`): `{entities, events,
    facts, quantities, relations, seeds}` over the numbered sentences the program sends (`stories.describe_context`), or
    None when the call failed. Hold it to the text with `stories.structure_checks` and put it with the text in
    `stories.structure_story`; it is a draft until a person has looked."""
    from strata_python.stories import describe_context

    return _story_answer(
        "describe", describe_context(story), app, priority, model, timeout, max_tokens=STORY_DESCRIBE_MAX_TOKENS
    )


def run_story(
    spec: Mapping[str, Any],
    app: str,
    *,
    n: int = 3,
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
    priority: Priority = "normal",
    model: str | None = None,
    timeout: float | None = None,
) -> BestOfN | None:
    """Write a story and improve it with up to `n` judged edit rounds (`stories.best_of_n` over the three calls
    above, every candidate kept); a `stories.BestOfN`, or None when there was no draft. A failed judge call leaves
    that candidate unjudged and a failed edit call costs its round (no candidate), as `best_of_n` does for None."""
    from strata_python.stories import best_of_n

    draft = write_story(spec, app, priority=priority, model=model, timeout=timeout)
    if draft is None:
        return None
    return best_of_n(
        spec,
        draft,
        lambda story: judge_story(spec, story, app, priority=priority, model=model, timeout=timeout),
        lambda story, issues, weakest: edit_story(
            spec, story, issues, weakest, app, priority=priority, model=model, timeout=timeout
        ),
        n=n,
        known=known,
        cfg=cfg,
    )


def generate_image(
    prompt: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any
) -> Json:
    """A picture from a prompt (role `image-generate`, `GeneratedImage.from_json`): params negative_prompt, width,
    height (multiples of 16, default 1024), steps, cfg_scale, sampler, seed (random unless given; always returned),
    ref_images (paths to edit from or refer to)."""
    params["prompt"] = prompt
    _abs(params, "ref_images")
    return run("image-generate", params, app, priority=priority, model=model)


def embed(
    app: str,
    paths: Sequence[str] = (),
    texts: Sequence[str] = (),
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """CLIP vectors, L2-normalised, for pictures and prompts (role `image-embed`, `Embeddings.from_json`): a dot
    product is a cosine similarity. params: array ({path, key?, bgr?}: images in an .npy/.npz), resize ('crop' or
    'square'), out (an .npz to write instead of answering with the numbers, for thousands of pictures)."""
    if paths:
        params["paths"] = list(paths)
    if texts:
        params["texts"] = list(texts)
    _abs(params, "paths", "out")
    if isinstance(params.get("array"), dict):
        params["array"] = {**params["array"], "path": os.path.abspath(params["array"]["path"])}
    return run("image-embed", params, app, priority=priority, model=model)


def embed_text(
    texts: Sequence[str],
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    *,
    batch: int = 64,
    timeout: float | None = None,
) -> TextEmbeddings:
    """Vectors of texts for retrieval and comparison (role `text-embed`), one per text in order: the texts go in
    batches of `batch` (the service's own cap on a call), and a batch answered with the wrong number of vectors is a
    `JobFailed` naming it, not a silent misalignment. `model` is the one that made them (the same for every batch: later batches are pinned to the one the first resolved),
    which a store should keep with each vector: vectors of two models are not comparable."""
    vectors: list[list[float]] = []
    made: str | None = None
    for i in range(0, len(texts), batch):
        part = list(texts[i : i + batch])
        # Pin later batches to the model the first one resolved, so a default that changes mid-call cannot mix spaces.
        result, provenance = run_with_provenance("text-embed", {"texts": part}, app, priority, model or made, timeout)
        got = result.get("vectors")
        if not isinstance(got, list) or len(cast("list[Any]", got)) != len(part):
            raise JobFailed(f"text-embed answered {len(part)} texts without one vector for each")
        vectors.extend(_floats(v) for v in cast("list[Any]", got))
        made = made or provenance.model
    return TextEmbeddings(vectors, made, len(vectors[0]) if vectors else 0)


def face_kind(
    path: str | None,
    app: str,
    boxes: Sequence[Sequence[float]] = (),
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """Whether each face is a real person or a statue, picture, toy or animal (role `face-kind`,
    `FaceKinds.from_json`): an image `path` and the `boxes` the faces role gave ([x1, y1, x2, y2]), or path=None and
    array={path, key?, bgr?} of face crops already cut."""
    if path is not None:
        params["path"] = os.path.abspath(path)
        params["boxes"] = [list(b) for b in boxes]
    if isinstance(params.get("array"), dict):
        params["array"] = {**params["array"], "path": os.path.abspath(params["array"]["path"])}
    return run("face-kind", params, app, priority=priority, model=model)


def denoise_audio(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Noise out of recorded sound, speech kept clear (role `denoise-audio`, `CleanAudio.from_json`): params clip
    (start, end), highpass (Hz), atten_lim_db, finish ("strata360" or "none"), lufs (None keeps the level), and the
    engine's own. The WAV at `path` is the service's copy."""
    params["path"] = os.path.abspath(path)
    if "clip" in params:
        params["clip"] = list(params["clip"])
    return run("denoise-audio", params, app, priority=priority, model=model)


def audio_quality(
    path: str,
    app: str,
    reference: str | None = None,
    metrics: Sequence[str] | None = None,
    priority: Priority = "normal",
    model: str | None = None,
) -> Json:
    """How good a speech recording sounds, measured (role `audio-quality`, `AudioQuality.from_json`): DNSMOS and
    SQUIM without a reference, si_sdr, pesq and estoi against a clean `reference`. `metrics` picks among "dnsmos",
    "squim" and "intrusive" (default all that apply)."""
    params: dict[str, Any] = {"path": os.path.abspath(path)}
    if reference is not None:
        params["reference"] = os.path.abspath(reference)
    if metrics is not None:
        params["metrics"] = list(metrics)
    return run("audio-quality", params, app, priority=priority, model=model)


def music_analysis(
    path: str,
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
) -> Json:
    """What a DJ needs to know about a track (role `music-analysis`): `bpm`, `beats`, `downbeats`, `steady`, `key` (a
    Camelot code or None), `lufs`, `energy`, `energy_curve`, `start_s` and `end_s`. `mix.Analysis.from_json` reads it."""
    return run("music-analysis", {"path": os.path.abspath(path)}, app, priority=priority, model=model)


def speaker_embeddings(
    items: Sequence[tuple[str, tuple[float, float] | None]],
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
) -> Json:
    """One voice vector per stretch of speech, to tell speakers apart (role `speaker-embedding`,
    `SpeakerEmbeddings.from_json`): `items` are (path, (start, end) seconds or None for the whole file), answered in
    that order. A file named by several items is decoded once, so give every sentence of one recording in one call."""
    asked: list[Json] = []
    for path, clip in items:
        item: Json = {"path": os.path.abspath(path)}
        if clip is not None:
            item["clip"] = [float(clip[0]), float(clip[1])]
        asked.append(item)
    return run("speaker-embedding", {"items": asked}, app, priority=priority, model=model)


def enhance_video(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Old video made better: deinterlaced, upscaled and restored into a playable MP4 (role `video-enhance`,
    `EnhancedVideo.from_json`): params deinterlace, field_order, crop [x, y, w, h], prep_size and size [w, h],
    regions [{id, label, box}], stills, crf, seed, cleanup, quality. Long clips take minutes: give `timeout` to
    `run` instead when the app must not wait that long."""
    params["path"] = os.path.abspath(path)
    return run("video-enhance", params, app, priority=priority, model=model)


def shot_boundaries(
    path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any
) -> Json:
    """Where a video cuts from one shot to the next, and its black stretches (role `shot-boundaries`,
    `Shots.from_json`): params clip [start, end] seconds, threshold, min_shot_s, width, deinterlace, black (default
    true), black_min_s, black_pixel, scores (every frame's score too: a long list). A tape takes minutes on the CPU:
    give `timeout` to `run` instead when the app must not wait that long."""
    params["path"] = os.path.abspath(path)
    return run("shot-boundaries", params, app, priority=priority, model=model)


def face_tracks(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Faces in a video followed from frame to frame, one track per person per shot, each with its span, boxes,
    embedding and best stills (role `face-tracks`, `FaceTracks.from_json`): params clip [start, end] seconds, cuts
    (seconds: no track runs across one), fps, tracker, stills, still_gap_s, images, out_dir (where the stills' frames
    are written), max_side. Boxes are in the video's pixels; a still's frame is decoded at most `max_side` across.
    A long video takes about as long as it plays: give `timeout` to `run` instead when the app must not wait."""
    params["path"] = os.path.abspath(path)
    if params.get("out_dir"):
        params["out_dir"] = os.path.abspath(str(params["out_dir"]))
    return run("face-tracks", params, app, priority=priority, model=model)


def face_judge(
    items: Sequence[Mapping[str, Any]],
    app: str,
    priority: Priority = "low",
    model: str | None = None,
    **params: Any,
) -> Json:
    """Embed aligned face crops with the untouched judge recogniser (role `face-judge`, `FaceJudgeAnswer.from_json`):
    each item is `{path, kps?, box?}`, returning one unit-normalised embedding and its pre-normalisation quality `norm`."""
    out_items: list[Json] = []
    for it in items:
        d = dict(it)
        if isinstance(d.get("path"), str) and d["path"]:
            d["path"] = os.path.abspath(d["path"])
        out_items.append(d)
    params["items"] = out_items
    return run("face-judge", params, app, priority=priority, model=model)


def face_restore_blind(
    path: str,
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """Blind single-face restoration (role `face-restore-blind`, `FaceRestoreAnswer.from_json`): params `out` (path to
    write, optional), `w` / `fidelity` (e.g. CodeFormer weight in [0, 1]), `upscale`, `aligned`, `seed`. Outputs carry
    honest D15 evidence class (`observed` for C0 classical / Lanczos, `synthesised` for blind generative priors)."""
    params["path"] = os.path.abspath(path)
    _abs(params, "out")
    return run("face-restore-blind", params, app, priority=priority, model=model)


def face_restore_ref(
    path: str,
    references: Sequence[str | Mapping[str, Any]],
    app: str,
    priority: Priority = "normal",
    model: str | None = None,
    **params: Any,
) -> Json:
    """Reference-guided face restoration (role `face-restore-ref`, `FaceRestoreAnswer.from_json`): `references` is a
    sequence of image paths or `{path, weight?, kps?, box?, age_gap_years?}` dicts from `clients.faces.select_references`;
    params `out` (optional), `seed`, `steps`, `cfg`, `aligned`."""
    params["path"] = os.path.abspath(path)
    _abs(params, "out")
    out_refs: list[Json] = []
    for ref in references:
        if isinstance(ref, str):
            out_refs.append({"path": os.path.abspath(ref)})
        else:
            d = dict(ref)
            if isinstance(d.get("path"), str) and d["path"]:
                d["path"] = os.path.abspath(d["path"])
            out_refs.append(d)
    params["references"] = out_refs
    return run("face-restore-ref", params, app, priority=priority, model=model)


def diarize(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Who spoke when (role `diarize`, `Diarization.from_json`): params clip [start, end] seconds, num_speakers or
    min_speakers / max_speakers when known, min_turn_s, tracks (True: one FLAC per voice as well, the source's own sound
    silenced outside that voice's turns, written where the service keeps its outputs: copy them if they must last),
    pad_s, fade_s. Voices are anonymous (S1, S2, ... in order of first speech) and times are seconds in the file. A tape
    takes a minute or two on the GPU: give `timeout` to `run` instead when the app must not wait that long. Pick a
    model with `model=` (pyannote-community-1, diarizen-large-v2, nemotron-3-diarization) to compare them."""
    params["path"] = os.path.abspath(path)
    if params.get("clip"):
        params["clip"] = [float(x) for x in params["clip"]]
    return run("diarize", params, app, priority=priority, model=model)


def separate_audio(path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any) -> Json:
    """Split a soundtrack into speech, music, sound effects (`sfx`) and a lossless `residual` stem (role
    `separate-audio`, `SeparatedAudio.from_json`): params `clip` ([start, end] seconds), `stems` (subset of
    ["speech", "music", "sfx", "residual"], default all four), `out_dir` (where the 24-bit 48 kHz mono FLACs are
    written). Copy the returned files if they must last."""
    params["path"] = os.path.abspath(path)
    if params.get("clip"):
        params["clip"] = [float(x) for x in params["clip"]]
    if params.get("out_dir"):
        params["out_dir"] = os.path.abspath(str(params["out_dir"]))
    return run("separate-audio", params, app, priority=priority, model=model)


def separate_speech(
    path: str, app: str, priority: Priority = "normal", model: str | None = None, **params: Any
) -> Json:
    """Separate overlapping speakers in a speech clip into individual 16 kHz mono tracks (role `separate-speech`,
    `SeparatedSpeech.from_json`): params `clip` ([start, end] seconds), `out_dir` (where the 24-bit 16 kHz mono
    FLACs are written). Copy the returned files if they must last."""
    params["path"] = os.path.abspath(path)
    if params.get("clip"):
        params["clip"] = [float(x) for x in params["clip"]]
    if params.get("out_dir"):
        params["out_dir"] = os.path.abspath(str(params["out_dir"]))
    return run("separate-speech", params, app, priority=priority, model=model)


def role_model(role: str) -> str | None:
    """The model that serves `role` now (from the service's registry), or None for an unknown role. Apps key their
    caches on it, so output made by an earlier model is made again when an eval changes the role's model."""
    roles = cast("list[Json]", _call("GET", "/api/registry").get("roles", []))
    return next((cast("str", r["model"]) for r in roles if r["key"] == role), None)


@dataclass(frozen=True)
class RoleModel:
    """One model an app can ask for by key in a role (`model=` on `run`, `submit` and the shortcuts): its `key`, display
    `name`, the `backend` and `kind` (`local`, `api`, `subscription`) that serve it, its quality `tier` (or None), whether
    its inputs `leaves` this machine, and whether it is the role's `current` default."""

    key: str
    name: str
    backend: str
    kind: str
    tier: int | None
    leaves: bool
    current: bool


def role_models(role: str) -> list[RoleModel]:
    """The models that can serve `role` and are callable now (`GET /api/roles/{role}/models`), for a model picker: pass
    a `key` as `model=` to ask for it, or nothing for the role's default. An unknown role is a `JobFailed` naming it."""
    rows = cast("list[Json]", _call("GET", f"/api/roles/{urllib.parse.quote(role)}/models").get("models", []))
    return [
        RoleModel(
            key=str(r["key"]),
            name=str(r.get("name") or r["key"]),
            backend=str(r.get("backend") or ""),
            kind=str(r.get("kind") or ""),
            tier=None if r.get("tier") is None else int(r["tier"]),
            leaves=bool(r.get("leaves")),
            current=bool(r.get("current")),
        )
        for r in rows
    ]


@dataclass(frozen=True)
class FaceJudgeItem:
    """One face scored by `face-judge`: its unit-normalised embedding and pre-normalisation quality `norm`."""

    embedding: list[float]
    norm: float

    @classmethod
    def from_json(cls, d: Json) -> FaceJudgeItem:
        emb = cast("list[Any]", d.get("embedding") or [])
        return cls([float(x) for x in emb], float(d.get("norm") or 0.0))


@dataclass(frozen=True)
class FaceJudgeAnswer:
    """Typed answer of the `face-judge` role: one embedding + quality norm per input item."""

    dim: int
    items: list[FaceJudgeItem]
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> FaceJudgeAnswer:
        raw_items = cast("list[Json]", d.get("items") or [])
        items = [FaceJudgeItem.from_json(x) for x in raw_items]
        dim = int(d.get("dim") or (len(items[0].embedding) if items else 0))
        return cls(dim=dim, items=items, raw=d)


@dataclass(frozen=True)
class FaceRestoreAnswer:
    """Typed answer of `face-restore-blind` and `face-restore-ref`: restored image path plus D15 evidence provenance
    (`evidence_class`: `'observed'`, `'identity_supported'`, or `'synthesised'`; optional per-pixel `evidence_mask` PNG)."""

    path: str
    evidence_class: str | None = None
    evidence_mask: str | None = None
    width: int | None = None
    height: int | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> FaceRestoreAnswer:
        return cls(
            str(d["path"]),
            _opt_str(d, "evidence_class"),
            _opt_str(d, "evidence_mask"),
            _opt_int(d, "width"),
            _opt_int(d, "height"),
            _opt_str(d, "model"),
            _opt_float(d, "seconds"),
            d,
        )


@dataclass(frozen=True)
class RoleSettings:
    """The model that serves a role now and its `settings_hash` (see `Provenance`); the hash is None from a service
    older than the one that reports it."""

    model: str
    settings_hash: str | None


def role_settings(role: str) -> RoleSettings | None:
    """`role_model` with the settings hash: a cache keyed on both is made again when the role's model changes, and
    also when that model's options change under the same key (a threshold in the service's models.toml). None for an
    unknown role."""
    roles = cast("list[Json]", _call("GET", "/api/registry").get("roles", []))
    r = next((r for r in roles if r["key"] == role), None)
    return None if r is None else RoleSettings(str(r["model"]), _opt_str(r, "settings_hash"))


class Lease:
    """A held lease: `.id`, `.job` (the row when granted). Heartbeats run on a daemon thread until `release()`."""

    def __init__(self, job: Json, ttl_s: float) -> None:
        self.id: int = int(job["id"])
        self.job = job
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._beat, args=(max(ttl_s / 3, 1.0),), daemon=True)
        self._t.start()

    def _beat(self, every: float) -> None:
        while not self._stop.wait(every):
            with contextlib.suppress(Exception):
                _call("POST", f"/api/leases/{self.id}/heartbeat", timeout=10)

    def release(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):
            _call("DELETE", f"/api/leases/{self.id}", timeout=10)


def acquire(
    app: str,
    vram_gb: float | None = None,
    ttl_s: float = 120,
    priority: Priority = "normal",
    note: str | None = None,
    timeout: float | None = None,
) -> Lease:
    """Ask for the GPU and wait until it is granted; returns a Lease (call `.release()`), TimeoutError after
    `timeout` (the request is withdrawn)."""
    body = {"app": app, "vram_gb": vram_gb, "ttl_s": ttl_s, "priority": priority, "note": note, "pid": os.getpid()}
    j = _call("POST", "/api/leases", body)
    end = None if timeout is None else time.monotonic() + timeout
    last_beat = time.monotonic()
    while j["status"] == "queued":
        if end is not None and time.monotonic() >= end:
            with contextlib.suppress(Exception):
                _call("DELETE", f"/api/leases/{j['id']}", timeout=10)
            raise TimeoutError(f"the GPU was not free within {timeout} s")
        if time.monotonic() - last_beat > ttl_s / 3:  # a queued request is kept alive too
            _call("POST", f"/api/leases/{j['id']}/heartbeat", timeout=10)
            last_beat = time.monotonic()
        step = min(POLL_S, ttl_s / 3) if end is None else max(min(POLL_S, ttl_s / 3, end - time.monotonic()), 0)
        j = _call("GET", f"/api/leases/{j['id']}?wait={step:.1f}")
    if j["status"] != "running":
        raise JobFailed(f"lease {j['id']} was {j['status']}", j)
    return Lease(j, ttl_s)


@contextlib.contextmanager
def gpu_lease(
    app: str,
    vram_gb: float | None = None,
    ttl_s: float = 120,
    priority: Priority = "normal",
    note: str | None = None,
    timeout: float | None = None,
    required: bool = False,
) -> Generator[Lease | None]:
    """`with gpu_lease('strata-stills', vram_gb=4):` 4 GB of the GPU are this app's for the block, and other work goes
    on in the rest (give the most this block will use); with vram_gb=None the whole GPU, and nothing else runs.
    Without the service: yields None and runs the block anyway, with a warning (or raises Unavailable when
    `required`)."""
    try:
        lease = acquire(app, vram_gb, ttl_s, priority, note, timeout)
    except Unavailable:
        if required:
            raise
        warnings.warn("strata-models is not running: using the GPU without a lease", RuntimeWarning, stacklevel=3)
        lease = None
    try:
        yield lease
    finally:
        if lease is not None:
            lease.release()


# --- typed results: what each role returns -------------------------------------------------------------------------


def _floats(v: object) -> list[float]:
    return [float(x) for x in cast("Sequence[Any]", v)] if isinstance(v, list) else []


def _box(v: object) -> tuple[int, int, int, int]:
    x, y, w, h = (int(a) for a in cast("Sequence[Any]", v))
    return (x, y, w, h)


def _opt_float(d: Json, key: str) -> float | None:
    v = d.get(key)
    return None if v is None else float(v)


@dataclass(frozen=True)
class OcrWord:
    text: str
    box: tuple[int, int, int, int]  # x, y, w, h in the (cleaned) picture's pixels
    conf: float  # 0-100

    @classmethod
    def from_json(cls, d: Json) -> OcrWord:
        return cls(str(d["text"]), _box(d["box"]), float(d.get("conf", 0)))


@dataclass(frozen=True)
class OcrLine:
    text: str
    box: tuple[int, int, int, int]
    conf: float
    block: int
    words: list[OcrWord]

    @classmethod
    def from_json(cls, d: Json) -> OcrLine:
        words = [OcrWord.from_json(w) for w in cast("list[Json]", d.get("words", []))]
        return cls(str(d["text"]), _box(d["box"]), float(d.get("conf", 0)), int(d.get("block", 0)), words)


@dataclass(frozen=True)
class OcrPage:
    """Role `ocr`: the page's text in reading order, its lines and words with boxes."""

    width: int
    height: int
    text: str
    lines: list[OcrLine]
    engine: str | None = None
    lang: str | None = None
    seconds: float | None = None
    pdf: str | None = None  # the searchable PDF, when `pdf=` asked for one
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> OcrPage:
        lines = [OcrLine.from_json(ln) for ln in cast("list[Json]", d.get("lines", []))]
        return cls(
            int(d["width"]), int(d["height"]), str(d.get("text", "")), lines, d.get("engine"), d.get("lang"),
            _opt_float(d, "seconds"), d.get("pdf"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    word: str
    probability: float | None = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass(frozen=True)
class Transcript:
    """Roles `transcribe` and `transcribe-fast`: segments in time order, with words when word_timestamps is on."""

    language: str | None
    duration: float | None
    segments: list[Segment]
    language_probability: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments).strip()

    @classmethod
    def from_json(cls, d: Json) -> Transcript:
        segments = [
            Segment(
                float(s["start"]),
                float(s["end"]),
                str(s.get("text", "")),
                [
                    Word(float(w["start"]), float(w["end"]), str(w["word"]), _opt_float(w, "probability"))
                    for w in cast("list[Json]", s.get("words", []))
                ],
                _opt_float(s, "avg_logprob"),
                _opt_float(s, "no_speech_prob"),
            )
            for s in cast("list[Json]", d.get("segments", []))
        ]
        return cls(d.get("language"), _opt_float(d, "duration"), segments, _opt_float(d, "language_probability"), d)


@dataclass(frozen=True)
class Face:
    """One face, in the original image's pixels. Each field is there only when `fields` asked for it."""

    bbox: list[float]  # x1, y1, x2, y2
    kps: list[list[float]]  # five landmarks, [x, y] each
    det_score: float | None
    embedding: list[float]  # normed, 512 for buffalo_l
    pose: list[float]  # pitch, yaw, roll

    @classmethod
    def from_json(cls, d: Json) -> Face:
        kps = [_floats(p) for p in cast("list[Any]", d.get("kps", []))]
        return cls(
            _floats(d.get("bbox")), kps, _opt_float(d, "det_score"), _floats(d.get("embedding")), _floats(d.get("pose"))
        )


@dataclass(frozen=True)
class Faces:
    """Role `faces` for one image (with `paths=`, the result's `images` are one each)."""

    width: int
    height: int
    faces: list[Face]
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Faces:
        return cls(
            int(d["width"]), int(d["height"]), [Face.from_json(f) for f in cast("list[Json]", d.get("faces", []))], d
        )

    @classmethod
    def many(cls, d: Json) -> list[Faces]:
        """The `images` of a several-image result, in the order of `paths`."""
        return [cls.from_json(i) for i in cast("list[Json]", d.get("images", []))]


@dataclass(frozen=True)
class Speech:
    """Role `speak`: a WAV on this machine (the service's copy) and how it was made."""

    path: str
    duration_s: float
    sample_rate: int
    engine: str | None = None
    voice: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Speech:
        voice = d.get("voice")
        return cls(
            str(d["path"]), float(d["duration_s"]), int(d["sample_rate"]), d.get("engine"),
            None if voice is None else str(voice), _opt_float(d, "seconds"), d,
        )  # fmt: skip


def _opt_str(d: Json, key: str) -> str | None:
    v = d.get(key)
    return None if v is None else str(v)


def _opt_int(d: Json, key: str) -> int | None:
    v = d.get(key)
    return None if v is None else int(v)


def _floats_map(v: object) -> dict[str, float]:
    return {str(k): float(x) for k, x in cast("dict[str, Any]", v).items()} if isinstance(v, dict) else {}


@dataclass(frozen=True)
class Answer:
    """`ask`'s roles: the model's text, and with a schema its parsed answer in `json` (None when it did not parse)."""

    text: str
    json: Any = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    seconds: float | None = None
    model: str | None = None
    cost_usd: float | None = None  # cloud models
    provider: str | None = None  # cloud models
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Answer:
        return cls(
            str(d.get("text", "")), d.get("json"), _opt_int(d, "tokens_in"), _opt_int(d, "tokens_out"),
            _opt_float(d, "seconds"), _opt_str(d, "model"), _opt_float(d, "cost_usd"), _opt_str(d, "provider"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class TextEmbeddings:
    """`embed_text`: one vector per text, in the order sent, the model that made them and their width (0 for no texts)."""

    vectors: list[list[float]]
    model: str | None
    dim: int


@dataclass(frozen=True)
class ChatToolCall:
    """One tool invocation emitted by a `chat` turn."""

    id: str
    name: str
    arguments: Json = field(default_factory=lambda: {})
    # Gemini 3 returns an opaque signature with each call and refuses (400) the next turn unless the call is sent back with it,
    # so a caller replaying the call in its history must keep this field (the strata-models service passes it through).
    thought_signature: str | None = None

    @classmethod
    def from_json(cls, d: Json, *, index: int = 0) -> ChatToolCall:
        fn = d.get("function")
        if isinstance(fn, dict):
            fn_map = cast("Json", fn)
            name = str(fn_map.get("name") or "")
            raw_args: Any = fn_map.get("arguments", "{}")
        else:
            name = str(d.get("name") or "")
            raw_args = d.get("arguments", {})
        if isinstance(raw_args, str):
            parsed: Any = json.loads(raw_args) if raw_args.strip() else {}
            args: Json = cast("Json", parsed) if isinstance(parsed, dict) else {}
        elif isinstance(raw_args, dict):
            args = dict(cast("Json", raw_args))
        else:
            args = {}
        sig = d.get("thought_signature")
        return cls(str(d.get("id") or f"call_{index}"), name, args, str(sig) if sig else None)


@dataclass(frozen=True)
class ChatUsage:
    """Token, prompt-cache, and cost accounting returned by `chat` (OpenAI or strata-models job shape)."""

    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost_usd: float = 0.0

    @classmethod
    def from_json(cls, d: Json) -> ChatUsage:
        prompt_details = d.get("prompt_tokens_details")
        cached = cast("Json", prompt_details).get("cached_tokens", 0) if isinstance(prompt_details, dict) else 0
        return cls(
            tokens_in=int(d.get("prompt_tokens", d.get("tokens_in", 0)) or 0),
            tokens_out=int(d.get("completion_tokens", d.get("tokens_out", 0)) or 0),
            cache_read=int(d.get("cache_read_input_tokens", d.get("cache_read", cached)) or 0),
            cache_write=int(d.get("cache_creation_input_tokens", d.get("cache_write", 0)) or 0),
            cost_usd=float(d.get("cost_usd", 0.0) or 0.0),
        )


@dataclass(frozen=True)
class ChatAnswer:
    """Role `chat` or `POST /v1/chat/completions`: assistant text, tool calls, stop reason, model and usage."""

    text: str = ""
    tool_calls: list[ChatToolCall] = field(default_factory=lambda: [])
    stop_reason: str = "stop"
    model: str | None = None
    usage: ChatUsage = field(default_factory=ChatUsage)
    batch_id: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> ChatAnswer:
        choices = d.get("choices")
        if isinstance(choices, list) and choices:
            choice = cast("Json", choices[0])
            msg = cast("Json", choice.get("message") or {})
            calls = [
                ChatToolCall.from_json(tc, index=i)
                for i, tc in enumerate(cast("list[Json]", msg.get("tool_calls") or []))
            ]
            raw_usage = d.get("usage")
            usage = ChatUsage.from_json(cast("Json", raw_usage)) if isinstance(raw_usage, dict) else ChatUsage()
            return cls(
                text=str(msg.get("content") or ""),
                tool_calls=calls,
                stop_reason=str(choice.get("finish_reason") or "stop"),
                model=_opt_str(d, "model"),
                usage=usage,
                batch_id=_opt_str(d, "batch_id") or _opt_str(d, "batch"),
                raw=d,
            )
        calls = [
            ChatToolCall.from_json(tc, index=i) for i, tc in enumerate(cast("list[Json]", d.get("tool_calls") or []))
        ]
        raw_usage = d.get("usage")
        usage = ChatUsage.from_json(cast("Json", raw_usage)) if isinstance(raw_usage, dict) else ChatUsage.from_json(d)
        return cls(
            text=str(d.get("text") or ""),
            tool_calls=calls,
            stop_reason=str(d.get("stop_reason") or "end_turn"),
            model=_opt_str(d, "resolved_model") or _opt_str(d, "model"),
            usage=usage,
            batch_id=_opt_str(d, "batch_id") or _opt_str(d, "batch"),
            raw=d,
        )


@dataclass(frozen=True)
class GeneratedImage:
    """Role `image-generate`: the picture on this machine (the service's copy) and the seed that makes it again."""

    path: str
    width: int
    height: int
    seed: int
    steps: int | None = None
    seconds: float | None = None
    model: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> GeneratedImage:
        return cls(
            str(d["path"]), int(d["width"]), int(d["height"]), int(d["seed"]), _opt_int(d, "steps"),
            _opt_float(d, "seconds"), _opt_str(d, "model"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class Embeddings:
    """Role `image-embed`: one vector per picture and per prompt, in the order sent. With `out=`, the vectors are in
    that .npz file and `images` and `texts` are empty (`raw` has their counts)."""

    images: list[list[float]]
    texts: list[list[float]]
    dim: int
    out: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Embeddings:
        def vectors(v: object) -> list[list[float]]:
            return [_floats(x) for x in cast("list[Any]", v)] if isinstance(v, list) else []

        return cls(vectors(d.get("images")), vectors(d.get("texts")), int(d["dim"]), _opt_str(d, "out"), d)


@dataclass(frozen=True)
class FaceKind:
    real: bool
    kind: str  # person, statue, picture, toy, animal
    probs: dict[str, float]


@dataclass(frozen=True)
class FaceKinds:
    """Role `face-kind`: one verdict per box (or crop), in order; `head` says whether a trained head or CLIP's
    zero-shot similarity decided."""

    faces: list[FaceKind]
    head: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> FaceKinds:
        kinds = [
            FaceKind(bool(f["real"]), str(f["kind"]), _floats_map(f.get("probs")))
            for f in cast("list[Json]", d.get("faces", []))
        ]
        return cls(kinds, _opt_str(d, "head"), d)


@dataclass(frozen=True)
class CleanAudio:
    """Role `denoise-audio`: a 48 kHz mono WAV (the service's copy), its loudness before and after, and how much the
    denoiser took out."""

    path: str
    duration_s: float
    sample_rate: int
    engine: str | None = None
    model: str | None = None
    lufs_in: float | None = None
    lufs_out: float | None = None
    removed_db: float | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> CleanAudio:
        return cls(
            str(d["path"]), float(d["duration_s"]), int(d["sample_rate"]), _opt_str(d, "engine"), _opt_str(d, "model"),
            _opt_float(d, "lufs_in"), _opt_float(d, "lufs_out"), _opt_float(d, "removed_db"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class AudioQuality:
    """Role `audio-quality`: each group only when it was asked for and could be measured, else empty.
    dnsmos: sig, bak, ovrl (1-5); squim: stoi (0-1), pesq (1-4.5), si_sdr (dB); intrusive: si_sdr, pesq, estoi."""

    dnsmos: dict[str, float]
    squim: dict[str, float]
    intrusive: dict[str, float]
    duration_s: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> AudioQuality:
        return cls(
            _floats_map(d.get("dnsmos")), _floats_map(d.get("squim")), _floats_map(d.get("intrusive")),
            _opt_float(d, "duration_s"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class MusicAnalysis:
    """Role `music-analysis`: one track. `bpm` is None for a track with no pulse (then `beats` and `downbeats` are empty), `key` a
    Camelot code or None; `steady` says the beats are one straight grid (a drum machine) rather than tracked. Times are seconds in
    the file; `energy_curve` is one 0-1 value a second. `to_analysis()` is what `mix.plan_mix` takes."""

    duration: float
    bpm: float | None
    beats: list[float]
    downbeats: list[float]
    steady: bool
    key: str | None
    key_confidence: float
    lufs: float
    energy: float
    energy_curve: list[float]
    start_s: float
    end_s: float
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> MusicAnalysis:
        return cls(
            float(d["duration"]), _opt_float(d, "bpm"), _floats(d.get("beats")), _floats(d.get("downbeats")), bool(d.get("steady")),
            _opt_str(d, "key"), float(d.get("key_confidence") or 0.0), float(d["lufs"]), float(d.get("energy") or 0.0),
            _floats(d.get("energy_curve")), float(d.get("start_s") or 0.0), float(d.get("end_s") or d["duration"]), d,
        )  # fmt: skip

    def to_analysis(self) -> Analysis:
        """The track as the mixer reads it; MixError when there is no tempo to mix on."""
        # From the typed fields, not `raw`: a MusicAnalysis built by hand has no raw, and a field the service left out reads here as the
        # same default `from_json` gave it (energy 0.0), so ordering does not change between the two.
        return Analysis.from_json(
            {
                "duration": self.duration, "bpm": self.bpm, "downbeats": self.downbeats, "lufs": self.lufs,
                "start_s": self.start_s, "end_s": self.end_s, "energy": self.energy, "key": self.key,
            }
        )  # fmt: skip


@dataclass(frozen=True)
class SpeakerEmbeddings:
    """Role `speaker-embedding`: one L2-normalised vector per item asked for, in order (a dot product is the cosine
    similarity: near 1 for one voice, near 0 for two), None for a stretch too short to place; `seconds` is how much of
    each was measured (a long one is measured on its middle)."""

    embeddings: list[list[float] | None]
    seconds: list[float]
    dim: int
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> SpeakerEmbeddings:
        vectors = cast("list[Any]", d.get("embeddings") or [])
        return cls(
            [None if v is None else _floats(v) for v in vectors], _floats(d.get("seconds")), int(d.get("dim") or 0), d
        )


@dataclass(frozen=True)
class VideoCrop:
    id: str
    label: str
    box: tuple[int, int, int, int]  # in source pixels
    path: str
    stills: list[str]


@dataclass(frozen=True)
class EnhancedVideo:
    """Role `video-enhance`: the MP4 (the service's copy), enlarged crops of the asked regions, still frames, and the
    quality readings that could be taken (ssim, psnr, flicker, sharpness, noise...)."""

    path: str
    width: int
    height: int
    fps: float | None
    frames: int | None
    crops: list[VideoCrop]
    stills: list[str]
    quality: dict[str, Any]
    engine: str | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> EnhancedVideo:
        crops = [
            VideoCrop(
                str(c.get("id", "")),
                str(c.get("label", "")),
                _box(c["box"]),
                str(c["path"]),
                [str(p) for p in cast("list[Any]", c.get("stills", []))],
            )
            for c in cast("list[Json]", d.get("crops", []))
        ]
        stills = [str(p) for p in cast("list[Any]", d.get("stills", []))]
        quality = cast("dict[str, Any]", d.get("quality") or {})
        return cls(
            str(d["path"]), int(d["width"]), int(d["height"]), _opt_float(d, "fps"), _opt_int(d, "frames"), crops,
            stills, quality, _opt_str(d, "engine"), _opt_str(d, "model"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class Cut:
    time: float  # seconds in the file: the first frame of the new shot
    frame: int  # that frame, counted from the first frame looked at (from 0)
    score: float  # how unlike the frame before it is, 0 to 1


@dataclass(frozen=True)
class Stretch:
    start: float
    end: float


@dataclass(frozen=True)
class Shots:
    """Role `shot-boundaries`: the cuts, the shots they make (end to end over the part looked at) and the stretches
    of black, with the frame rate and frame count read, and the threshold and minimum shot length it ran with.
    `scores` is every frame's score when it was asked for, else empty."""

    cuts: list[Cut]
    shots: list[Stretch]
    black: list[Stretch]
    fps: float | None
    frames: int | None
    duration: float | None
    threshold: float | None = None
    min_shot_s: float | None = None
    scores: list[float] = field(default_factory=lambda: [])
    engine: str | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Shots:
        def stretches(key: str) -> list[Stretch]:
            return [Stretch(float(x["start"]), float(x["end"])) for x in cast("list[Json]", d.get(key) or [])]

        cuts = [
            Cut(float(c["time"]), int(c["frame"]), float(c["score"])) for c in cast("list[Json]", d.get("cuts") or [])
        ]
        return cls(
            cuts, stretches("shots"), stretches("black"), _opt_float(d, "fps"), _opt_int(d, "frames"),
            _opt_float(d, "duration"), _opt_float(d, "threshold"), _opt_float(d, "min_shot_s"), _floats(d.get("scores") or []),
            _opt_str(d, "engine"), _opt_str(d, "model"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class TrackStill:
    """One of a track's best faces: when, its box (the video's pixels), the frame saved for it (`image`, a JPEG decoded
    at most `max_side` across, so its pixels may be fewer than the video's; None when `images` was false) and its
    embedding."""

    time: float
    bbox: list[float]
    det_score: float | None
    quality: float | None
    embedding: list[float]
    image: str | None = None
    kps: list[list[float]] = field(default_factory=lambda: [])
    pose: list[float] = field(default_factory=lambda: [])

    @classmethod
    def from_json(cls, d: Json) -> TrackStill:
        kps = [_floats(p) for p in cast("list[Any]", d.get("kps") or [])]
        return cls(
            float(d["time"]), _floats(d.get("bbox")), _opt_float(d, "det_score"), _opt_float(d, "quality"),
            _floats(d.get("embedding")), _opt_str(d, "image"), kps, _floats(d.get("pose")),
        )  # fmt: skip


@dataclass(frozen=True)
class FaceTrack:
    """One person's face through one shot: its span in seconds of the file, how many faces it joined, their mean
    quality, the quality-weighted mean embedding, its boxes ([time, x0, y0, x1, y1, det_score], the video's pixels)
    and its stills."""

    id: int
    shot: int | None
    start: float
    end: float
    faces: int
    quality: float | None
    embedding: list[float]
    boxes: list[list[float]]
    stills: list[TrackStill]

    @classmethod
    def from_json(cls, d: Json) -> FaceTrack:
        return cls(
            int(d["id"]), _opt_int(d, "shot"), float(d["start"]), float(d["end"]), int(d.get("faces") or 0),
            _opt_float(d, "quality"), _floats(d.get("embedding")), [_floats(b) for b in cast("list[Any]", d.get("boxes") or [])],
            [TrackStill.from_json(s) for s in cast("list[Json]", d.get("stills") or [])],
        )  # fmt: skip


@dataclass(frozen=True)
class FaceTracks:
    """Role `face-tracks` for one video: its tracks, the pairs of tracks seen in the same frame (`together`: two
    people, whatever their faces look like), the video's size (boxes are in its pixels), and how it ran."""

    tracks: list[FaceTrack]
    together: list[tuple[int, int]]
    width: int
    height: int
    fps: float | None = None
    duration: float | None = None
    tracker: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> FaceTracks:
        pairs = [(int(a), int(b)) for a, b in cast("list[Sequence[Any]]", d.get("together") or [])]
        return cls(
            [FaceTrack.from_json(t) for t in cast("list[Json]", d.get("tracks") or [])], pairs,
            int(d.get("width") or 0), int(d.get("height") or 0), _opt_float(d, "fps"), _opt_float(d, "duration"),
            _opt_str(d, "tracker"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Voice:
    """One voice of a diarization: its seconds of speech, its turns and when it first spoke."""

    id: str
    seconds: float
    turns: int
    first: float


@dataclass(frozen=True)
class VoiceTrack:
    """One voice's track: the source's sound (its rate and channels) silenced outside that voice's padded turns."""

    speaker: str
    path: str


@dataclass(frozen=True)
class Diarization:
    """Role `diarize`: the turns in time order (overlapping where two speak at once), each voice's totals, the speech
    and the overlap in seconds, and with `tracks` one file per voice. `clip` is the part looked at, None for all."""

    turns: list[SpeakerTurn]
    voices: list[Voice]
    speech_s: float | None
    overlap_s: float | None
    duration: float | None
    clip: tuple[float, float] | None
    tracks: list[VoiceTrack] = field(default_factory=lambda: [])
    engine: str | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> Diarization:
        clip = _floats(d.get("clip") or [])
        span = (clip[0], clip[1]) if len(clip) == 2 else None
        return cls(
            [SpeakerTurn(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in cast("list[Json]", d.get("turns") or [])],
            [Voice(str(v["id"]), float(v.get("seconds", 0.0)), int(v.get("turns", 0)), float(v.get("first", 0.0))) for v in cast("list[Json]", d.get("speakers") or [])],
            _opt_float(d, "speech_s"), _opt_float(d, "overlap_s"), _opt_float(d, "duration"), span,
            [VoiceTrack(str(t["speaker"]), str(t["path"])) for t in cast("list[Json]", d.get("tracks") or [])],
            _opt_str(d, "engine"), _opt_str(d, "model"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class SeparatedAudio:
    """Role `separate-audio`: isolated `speech`, `music`, `sfx`, and lossless `residual` FLAC stems plus per-stem RMS
    levels in dBFS."""

    stems: dict[str, str]
    levels_db: dict[str, float]
    duration: float | None
    sample_rate: int | None
    clip: tuple[float, float] | None
    engine: str | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> SeparatedAudio:
        clip = _floats(d.get("clip") or [])
        span = (clip[0], clip[1]) if len(clip) == 2 else None
        stems = {str(k): str(v) for k, v in cast("Mapping[str, Any]", d.get("stems") or {}).items()}
        levels = {str(k): float(v) for k, v in cast("Mapping[str, Any]", d.get("levels_db") or {}).items()}
        return cls(
            stems, levels, _opt_float(d, "duration"), _opt_int(d, "sample_rate"), span,
            _opt_str(d, "engine"), _opt_str(d, "model"), _opt_float(d, "seconds"), d,
        )  # fmt: skip


@dataclass(frozen=True)
class SeparatedSpeech:
    """Role `separate-speech`: individual speaker tracks separated from an overlapping speech clip."""

    sources: list[str]
    mix_level_db: float | None
    source_levels_db: list[float]
    duration: float | None
    sample_rate: int | None
    clip: tuple[float, float] | None
    engine: str | None = None
    model: str | None = None
    seconds: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> SeparatedSpeech:
        clip = _floats(d.get("clip") or [])
        span = (clip[0], clip[1]) if len(clip) == 2 else None
        levels = cast("Mapping[str, Any]", d.get("levels_db") or {})
        return cls(
            [str(p) for p in cast("list[Any]", d.get("sources") or [])],
            _opt_float(cast("Json", levels), "mix"),
            _floats(levels.get("sources") or []),
            _opt_float(d, "duration"), _opt_int(d, "sample_rate"), span,
            _opt_str(d, "engine"), _opt_str(d, "model"), _opt_float(d, "seconds"), d,
        )  # fmt: skip
