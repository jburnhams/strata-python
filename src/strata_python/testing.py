"""Shared test helpers for the strata apps: scripted stand-ins for the outside world and CLI runners.

Every app carried its own `tests/utils/fakes.py` (five drifted copies of the same code) and the same `cli` fixtures; they
live here once. The pytest plugin exposes the fakes as fixtures (`fake_urlopen`, `fake_popen`, `fake_run`, `no_sleep`),
so most tests never import this module; import it for `http_error`, `FakeResponse` and the CLI runners.

The fakes are a last resort for quick unit tests of many cases at a true external edge (a web API, an external
program). Prefer the real thing: the `http_server` fixture for HTTP, the actual program for subprocesses (AGENTS.md,
Testing policy).

  FakeResponse     what `urlopen` returns: `.read()`, `.status`, `.headers`, a context manager
  FakeUrlopen      a FIFO of scripted replies (bodies, FakeResponses, exceptions); `.calls` records each request
  http_error       an `HTTPError` with a JSON (or bytes) body, to queue as a reply
  FakePopen        `subprocess.Popen` that starts nothing; `.instances` lists every one made, `.returncode` is settable
  FakeRun          `subprocess.run` / `check_output`; `.returns` maps a command-line substring to stdout, `.code` fails
  Sleeper          `time.sleep` that returns at once and records `.delays`
  run_cli          an argparse `main(argv)` in this process -> CliResult; run_module the same as a real `python -m`
  assert_openapi_current  the committed schema file equals what the app answers now (cli.add_openapi writes it)
  sine_wav         a short PCM WAV of a tone (or silence), for an app's upload and `wav.read_wav` tests
  tiny_dng         a small camera raw file (a linear DNG) LibRaw reads, for `images` and an app's picture tests
  tiny_picture     a small picture in any format the `images` readers write (HEIC, AVIF, JPEG XL...), made in a child
  FakeModels       a stand-in strata-models service (jobs, leases, registry) for `strata_python.clients.models`; served
                   by the `fake_models` fixture. MODELS_RESULTS holds one reply per role in the service's shapes.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from typing import Any, ClassVar, cast

Body = bytes | str | Any  # bytes and str are sent as they are; anything else as JSON


def _encode(body: Body) -> bytes:
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode()
    return json.dumps(body).encode()


def _maybe_json(data: object) -> object:
    """A request body as the test wants to assert on it: parsed JSON when it is JSON, else as sent."""
    if not isinstance(data, (bytes, str)):
        return data
    try:
        return json.loads(data)
    except ValueError:
        return data


class FakeResponse:
    """What `urllib.request.urlopen` returns. `body` is bytes, str or anything JSON-serialisable."""

    def __init__(self, body: Body = b"", status: int = 200, headers: Mapping[str, str] | None = None) -> None:
        self.body = _encode(body)
        self._stream = io.BytesIO(
            self.body
        )  # reads consume it, so a chunked read loop reaches EOF as on a real response
        self.status = status
        self.headers: dict[str, str] = dict(headers or {})

    def read(self, n: int = -1) -> bytes:
        return self._stream.read(n)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def http_error(code: int, body: Body = None, url: str = "http://fake") -> urllib.error.HTTPError:
    """An `HTTPError` whose `.read()` gives `body` (JSON unless bytes; `{}` when None). Queue it as a reply."""
    return urllib.error.HTTPError(url, code, "error", Message(), io.BytesIO(_encode({} if body is None else body)))


@dataclass
class Call:
    """One request `FakeUrlopen` was asked to make. `call["url"]` works too, as in the apps' old copies."""

    url: str
    method: str | None
    timeout: float | None
    headers: dict[str, str]  # names lower-cased
    body: object  # parsed JSON when it is JSON

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


class FakeUrlopen:
    """A scripted `urlopen`. Queue replies in order, run the code, then assert on `.calls`:

        fake_urlopen.reply(http_error(429), {"ok": 1})   # the retry sees a 429, then a body

    A reply is a body, a `FakeResponse` or an exception (raised). A request with nothing queued fails the test rather
    than reaching the network."""

    def __init__(self) -> None:
        self.replies: list[object] = []
        self.calls: list[Call] = []

    def reply(self, *items: object) -> FakeUrlopen:
        self.replies.extend(items)
        return self

    def __call__(
        self, req: str | urllib.request.Request, data: bytes | None = None, timeout: float | None = None, **kw: object
    ) -> FakeResponse:
        if isinstance(req, str):
            call = Call(req, None, timeout, {}, _maybe_json(data))
        else:
            headers = {k.lower(): v for k, v in req.header_items()}
            call = Call(req.full_url, req.get_method(), timeout, headers, _maybe_json(req.data))
        self.calls.append(call)
        if not self.replies:
            raise AssertionError(f"unexpected HTTP request to {call.url} (no reply queued)")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, FakeResponse) else FakeResponse(reply)


class FakePopen:
    """Stands in for `subprocess.Popen`: records the command and keyword arguments, never starts anything.

    The `fake_popen` fixture hands each test its own subclass, so `.instances` starts empty and never leaks between
    tests. A test finishes a process by setting `fake_popen.instances[-1].returncode = 0`. File objects passed as
    stdin/stdout/stderr are recorded by name, not kept: holding them open would stop a test deleting its folder on
    Windows."""

    instances: ClassVar[list[FakePopen]] = []

    def __init__(self, cmd: Sequence[object], **kw: object) -> None:
        self.cmd = [str(c) for c in cmd]
        self.kw = {k: getattr(v, "name", v) if hasattr(v, "fileno") else v for k, v in kw.items()}
        self.pid = 4242 + len(type(self).instances)
        self.returncode: int | None = None
        type(self).instances.append(self)

    @classmethod
    def fresh(cls) -> type[FakePopen]:
        """A subclass with its own empty `.instances`."""
        return type("FakePopen", (cls,), {"instances": []})

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9

    def __enter__(self) -> FakePopen:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class FakeRun:
    """Stands in for `subprocess.run` and `check_output`: `.calls` holds each command as a list of strings;
    `.returns["ffprobe"] = b"..."` gives the stdout of any command whose line contains that text (default `b""`,
    returned as the test set it, bytes or str); `.code = 1` makes every command fail (raising only with `check=True`,
    as `subprocess.run` does; `check_output` always checks)."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.returns: dict[str, bytes | str] = {}
        self.code = 0

    def _out(self, cmd: Sequence[object]) -> bytes | str:
        line = " ".join(map(str, cmd))
        return next((v for k, v in self.returns.items() if k in line), b"")

    def __call__(self, cmd: Sequence[object], *a: object, **kw: object) -> subprocess.CompletedProcess[Any]:
        self.calls.append([str(c) for c in cmd])
        out = self._out(cmd)
        if self.code and kw.get("check"):
            raise subprocess.CalledProcessError(self.code, self.calls[-1], out)
        return subprocess.CompletedProcess(self.calls[-1], self.code, out, b"")

    def check_output(self, cmd: Sequence[object], *a: object, **kw: object) -> bytes | str:
        self.calls.append([str(c) for c in cmd])
        out = self._out(cmd)
        if self.code:
            raise subprocess.CalledProcessError(self.code, self.calls[-1], out)
        return out


@dataclass
class Sleeper:
    """`time.sleep` that returns at once; `.delays` records what was asked, so a test can assert on a backoff."""

    delays: list[float] = field(default_factory=lambda: [])

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@dataclass
class CliResult:
    stdout: str
    stderr: str
    code: int

    @property
    def out(self) -> str:
        return self.stdout + self.stderr


def run_cli(main: Callable[[list[str]], int | None], *args: object, check: bool = True) -> CliResult:
    """Run an argparse-style `main(argv)` in this process, capturing its output and exit code (a `SystemExit` counts).
    Raises AssertionError with the output on a non-zero exit unless `check=False`."""
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main([str(a) for a in args]) or 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (1 if e.code else 0)
            if isinstance(e.code, str):
                err.write(e.code + "\n")
    result = CliResult(out.getvalue(), err.getvalue(), code)
    if check and code:
        raise AssertionError(f"{' '.join(map(str, args))} exited {code}:\n{result.out}")
    return result


def run_module(
    module: str, *args: object, src: str | Path | None = None, check: bool = True, timeout: float = 300
) -> CliResult:
    """The same through a real `python -m module` process, for entry-point smoke tests and anything that must not
    share this process's state. `src` is put on PYTHONPATH (an app's `src` folder when it is not installed)."""
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    if src is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(src), *filter(None, [os.environ.get("PYTHONPATH")])])
    p = subprocess.run(  # noqa: S603 - the interpreter running the tests, on the app's own module
        [sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True, env=env, timeout=timeout
    )
    result = CliResult(p.stdout, p.stderr, p.returncode)
    if check and p.returncode:
        raise AssertionError(f"python -m {module} exited {p.returncode}:\n{result.out}")
    return result


# --- a stand-in strata-models ---------------------------------------------------------------------------------------

Json = dict[str, Any]
Result = Json | Callable[[Json], Json]

MODELS_RESULTS: dict[str, Json] = {
    "ocr": {
        "width": 1200, "height": 1800, "text": "CHAPTER I\nIt was a dark night.",
        "lines": [
            {"text": "CHAPTER I", "box": [100, 80, 300, 40], "conf": 96.5, "block": 1,
             "words": [{"text": "CHAPTER", "box": [100, 80, 200, 40], "conf": 97.0}, {"text": "I", "box": [320, 80, 20, 40], "conf": 96.0}]},
            {"text": "It was a dark night.", "box": [100, 160, 600, 30], "conf": 91.2, "block": 2, "words": []},
        ],
        "engine": "tesseract 5.5", "lang": "eng", "psm": 3, "clean": [], "seconds": 1.2, "model": "tesseract", "pdf": "/out/p.pdf",
    },
    "transcribe": {
        "language": "en", "language_probability": 0.99, "duration": 3.5,
        "segments": [{"start": 0.0, "end": 1.5, "text": " Hello", "avg_logprob": -0.2, "no_speech_prob": 0.01,
                      "words": [{"start": 0.0, "end": 1.5, "word": " Hello", "probability": 0.9}]},
                     {"start": 1.5, "end": 3.5, "text": " world.", "avg_logprob": -0.3, "no_speech_prob": 0.02}],
    },
    "faces": {"width": 640, "height": 480, "faces": [{"bbox": [1, 2, 30, 40], "kps": [[5, 6]] * 5, "det_score": 0.87, "embedding": [0.1] * 4, "pose": [1, 2, 3]}, {"bbox": [9, 9, 20, 20]}]},
    "speak": {"path": "/out/s.wav", "duration_s": 2.5, "sample_rate": 24000, "seconds": 0.8, "engine": "kokoro", "voice": "af_heart", "seed": 1, "speech_s": 2.1},
    "vision-language": {"text": '{"scene": "beach"}', "json": {"scene": "beach"}, "tokens_in": 812, "tokens_out": 9, "seconds": 1.4, "model": "qwen3.5-9b-vl", "peak_vram_mb": 7100},
    "chat": {
        "text": "ok", "tool_calls": [], "stop_reason": "end_turn", "resolved_model": "claude-haiku-5-5-api",
        "model": "claude-haiku-5-5-api", "tokens_in": 120, "tokens_out": 15, "cache_read": 0, "cache_write": 0,
        "cost_usd": 0.0002,
        "usage": {"tokens_in": 120, "tokens_out": 15, "cache_read": 0, "cache_write": 0, "cost_usd": 0.0002},
    },
    "image-generate": {"path": "/out/g.png", "width": 1024, "height": 768, "seed": 1234, "steps": 4, "seconds": 9.5, "peak_vram_mb": 9000, "model": "flux3-klein"},
    "image-embed": {"images": [[0.6, 0.8]], "texts": [[1.0, 0.0], [0.0, 1.0]], "dim": 2},
    "face-kind": {"faces": [{"real": True, "kind": "person", "probs": {"person": 0.97, "statue": 0.03}}, {"real": False, "kind": "statue", "probs": {}}], "head": "trained head.npz"},
    "denoise-audio": {"path": "/out/c.wav", "duration_s": 4.0, "sample_rate": 48000, "seconds": 0.7, "engine": "dfn3", "model": "deepfilternet3", "lufs_in": -31.2, "lufs_out": -14.0, "removed_db": 6.5},
    "speaker-embedding": {"dim": 2, "embeddings": [[0.6, 0.8], None, [0.8, 0.6]], "seconds": [3.2, 0.3, 30.0]},
    "audio-quality": {"dnsmos": {"sig": 3.4, "bak": 3.9, "ovrl": 3.0}, "squim": {"stoi": 0.93, "pesq": 2.8, "si_sdr": 14.2}, "duration_s": 4.0},
    "music-analysis": {
        "duration": 214.3, "bpm": 126.0, "beats": [1.0, 1.476, 1.952], "downbeats": [1.0], "steady": True, "key": "8A", "key_confidence": 0.81,
        "lufs": -9.4, "energy": 0.7, "energy_curve": [0.4, 0.7], "start_s": 0.9, "end_s": 212.0, "sample_rate": 22050,
    },
    "video-enhance": {
        "path": "/out/v.mp4", "width": 1440, "height": 1080, "fps": 50.0, "frames": 400, "seconds": 61.0, "engine": "ffmpeg", "model": "video-lanczos",
        "crops": [{"id": "face", "label": "Gran", "box": [100, 50, 80, 80], "path": "/out/v-face.mp4", "stills": ["/out/v-face-3.png"]}],
        "stills": ["/out/v-1.png"], "enhance_s": 40.0, "quality": {"ssim": 0.91, "skipped": "no numpy"},
    },
    "face-tracks": {
        "tracks": [
            {"id": 1, "shot": 0, "start": 0.4, "end": 3.2, "faces": 28, "quality": 0.61, "embedding": [0.6, 0.8], "boxes": [[0.4, 10, 20, 50, 70, 0.9]],
             "stills": [{"time": 1.2, "bbox": [10, 20, 50, 70], "det_score": 0.93, "quality": 0.7, "sharpness": 0.5, "embedding": [0.6, 0.8], "kps": [[20, 30]], "pose": [1, 2, 3]}]},
            {"id": 2, "shot": 0, "start": 1.0, "end": 2.0, "faces": 10, "quality": 0.4, "embedding": [1.0, 0.0], "boxes": [[1.0, 100, 20, 140, 70, 0.8]],
             "stills": [{"time": 1.5, "bbox": [100, 20, 140, 70], "det_score": 0.8, "quality": 0.4, "sharpness": 0.3, "embedding": [1.0, 0.0]}]},
        ],
        "together": [[1, 2]], "shots": [{"start": 0.0, "end": 4.0}], "fps": 10.0, "frames": 40, "width": 720, "height": 576,
        "duration": 4.0, "tracker": "byte", "seconds": 3.1, "model": "buffalo_l",
    },
    "shot-boundaries": {
        "cuts": [{"time": 4.0, "frame": 100, "score": 0.82}, {"time": 9.36, "frame": 234, "score": 0.41}],
        "shots": [{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 9.36}, {"start": 9.36, "end": 12.0}],
        "black": [{"start": 3.6, "end": 4.0}], "fps": 25.0, "frames": 300, "duration": 12.0, "threshold": 0.3,
        "min_shot_s": 0.6, "width": 160, "deinterlace": True, "engine": "ffmpeg 7.1", "seconds": 0.4, "model": "ffmpeg-scene-score",
    },
    "diarize": {
        "turns": [{"start": 0.5, "end": 2.0, "speaker": "S1"}, {"start": 1.8, "end": 4.0, "speaker": "S2"}, {"start": 4.4, "end": 6.0, "speaker": "S1"}],
        "speakers": [{"id": "S1", "seconds": 3.1, "turns": 2, "first": 0.5}, {"id": "S2", "seconds": 2.2, "turns": 1, "first": 1.8}],
        "speech_s": 5.3, "overlap_s": 0.2, "duration": 8.0, "clip": None,
        "tracks": [{"speaker": "S1", "path": "/out/tape-S1.flac"}, {"speaker": "S2", "path": "/out/tape-S2.flac"}],
        "engine": "pyannote.audio 4.0.1", "device": "cuda", "seconds": 1.4, "model": "pyannote/speaker-diarization-community-1",
    },
    "separate-audio": {
        "stems": {"speech": "/out/speech.flac", "music": "/out/music.flac", "sfx": "/out/sfx.flac", "residual": "/out/residual.flac"},
        "levels_db": {"mix": -14.0, "speech": -16.0, "music": -22.0, "sfx": -24.0, "residual": -48.0},
        "duration": 8.0, "sample_rate": 48000, "clip": None,
        "engine": "bandit-v2", "device": "cuda", "seconds": 3.8, "model": "bandit-v2-multi",
    },
    "separate-speech": {
        "sources": ["/out/src0.flac", "/out/src1.flac"],
        "levels_db": {"mix": -18.0, "sources": [-20.0, -21.0]},
        "duration": 2.0, "sample_rate": 16000, "clip": [1.8, 2.0],
        "engine": "tiger", "device": "cuda", "seconds": 0.2, "model": "tiger-speech",
    },
    "face-judge": {
        "dim": 4,
        "items": [{"embedding": [1.0, 0.0, 0.0, 0.0], "norm": 22.5}],
    },
    "text-embed": {"vectors": [[0.6, 0.8, 0.0]], "dim": 3, "model": "bge-m3"},
    "face-restore-blind": {
        "path": "/out/face-blind.png",
        "evidence_class": "synthesised",
        "evidence_mask": None,
        "width": 512,
        "height": 512,
        "model": "codeformer",
        "seconds": 0.4,
    },
    "face-restore-ref": {
        "path": "/out/face-ref.png",
        "evidence_class": "identity_supported",
        "evidence_mask": "/out/face-ref-mask.png",
        "width": 512,
        "height": 512,
        "model": "ref-ldm",
        "seconds": 1.8,
    },
}  # fmt: skip
"""One reply per role in the service's own shapes (taken from its runtimes), so `Shape.from_json` reads each one."""
for _role in ("transcribe-fast",):
    MODELS_RESULTS[_role] = MODELS_RESULTS["transcribe"]
for _role in ("text", "write", "judge-text", "judge-vision", "judge-audio"):
    MODELS_RESULTS[_role] = MODELS_RESULTS["vision-language"]


def assert_openapi_current(create_app: Callable[[], Any], path: str | os.PathLike[str]) -> None:
    """Fail, with the command to run, when the committed OpenAPI file at `path` is not what `create_app()` answers
    now: the unit test every app with generated web types writes."""
    from strata_python.web import openapi_text  # FastAPI only when asked

    file = Path(path)
    current = file.read_text(encoding="utf-8") if file.is_file() else None
    if current != openapi_text(create_app()):
        state = "missing" if current is None else "out of date"
        raise AssertionError(f"{file} is {state}: run the app's `openapi` command and commit the file")


def assert_openapi_types_current(
    openapi_path: str | os.PathLike[str],
    generated_py_path: str | os.PathLike[str],
    *,
    prefix: str = "",
) -> None:
    """Fail when a generated Python types module does not match its OpenAPI schema file."""
    from strata_python.openapi_types import generate_types, load_openapi

    expected = generate_types(load_openapi(openapi_path), prefix=prefix)
    out = Path(generated_py_path)
    current = out.read_text(encoding="utf-8") if out.is_file() else None
    if current != expected:
        prefix_arg = f" --prefix {prefix}" if prefix else ""
        state = "missing" if current is None else "out of date"
        raise AssertionError(
            f"{out} is {state}: run `strata-py-types {openapi_path} -o {out}{prefix_arg}` and commit the file"
        )


def _load_openapi_obj(app_or_schema: Any) -> Mapping[str, Any]:
    if isinstance(app_or_schema, (str, os.PathLike)):
        from strata_python.openapi_types import load_openapi

        return load_openapi(cast("str | os.PathLike[str]", app_or_schema))
    if isinstance(app_or_schema, Mapping):
        return cast("Mapping[str, Any]", app_or_schema)
    if hasattr(app_or_schema, "openapi"):
        return cast("Mapping[str, Any]", app_or_schema.openapi())
    app: Any = app_or_schema()
    return cast("Mapping[str, Any]", app.openapi())


def _model_field_names(model: Any) -> set[str]:
    import dataclasses

    if dataclasses.is_dataclass(model):
        return {f.name for f in dataclasses.fields(model)}
    pydantic_fields: object = getattr(model, "model_fields", None)
    if isinstance(pydantic_fields, Mapping):
        return {str(k) for k in cast("Mapping[str, Any]", pydantic_fields)}
    raise TypeError(f"{model!r} is neither a dataclass nor a Pydantic model.")


def assert_client_covers_openapi(
    app_or_schema: Any,
    *,
    client_routes: Mapping[tuple[str, str], str],
    model_fields: Mapping[str, type] = {},
    client_cls: type | None = None,
    path_prefix: str = "/api/v1",
    ignore_routes: Collection[tuple[str, str]] = (),
    ignore_fields: Mapping[str, Collection[str]] = {},
) -> None:
    """Fail when any OpenAPI route under `path_prefix` or any mapped schema property is missing from a Python client."""
    doc = _load_openapi_obj(app_or_schema)
    paths = cast("Mapping[str, Any]", doc.get("paths") or {})
    http_methods = {"get", "post", "put", "patch", "delete", "head", "options"}
    ignored_r = {(m.upper(), p) for m, p in ignore_routes}
    declared: set[tuple[str, str]] = set()
    for path, raw_ops in paths.items():
        if not path.startswith(path_prefix) or not isinstance(raw_ops, Mapping):
            continue
        for method in cast("Mapping[str, Any]", raw_ops):
            if method.lower() in http_methods:
                declared.add((method.upper(), str(path)))

    problems: list[str] = []
    covered = {(m.upper(), p) for m, p in client_routes}
    missing_routes = sorted(declared - covered - ignored_r)
    if missing_routes:
        problems.append("missing client routes: " + ", ".join(f"{m} {p}" for m, p in missing_routes))
    extra_routes = sorted(covered - declared)
    if extra_routes:
        problems.append("client routes absent from OpenAPI: " + ", ".join(f"{m} {p}" for m, p in extra_routes))
    if client_cls is not None:
        for (method, path), attr in sorted(client_routes.items()):
            if not callable(getattr(client_cls, attr, None)):
                problems.append(f"{client_cls.__name__}.{attr} (for {method} {path}) is missing or not callable")

    schemas = cast("Mapping[str, Any]", cast("Mapping[str, Any]", doc.get("components") or {}).get("schemas") or {})
    for schema_name, model_cls in sorted(model_fields.items()):
        schema_def = schemas.get(schema_name)
        if not isinstance(schema_def, Mapping):
            problems.append(f"schema {schema_name!r} not found in OpenAPI components.schemas")
            continue
        props = set(cast("Mapping[str, Any]", cast("Mapping[str, Any]", schema_def).get("properties") or {}))
        skip = set(ignore_fields.get(schema_name, ()))
        actual = _model_field_names(model_cls)
        missing_f = sorted(props - actual - skip)
        if missing_f:
            problems.append(f"{model_cls.__name__} missing fields from {schema_name}: {', '.join(missing_f)}")

    if problems:
        raise AssertionError("OpenAPI client contract drift:\n- " + "\n- ".join(problems))


def assert_test_double_matches_client(
    client_cls: type,
    double_cls: type,
    *,
    ignore: Collection[str] = (),
) -> None:
    """Fail when an in-memory test double omits a public method or diverges from its real client class signature."""
    import inspect

    skip = {"url", "available", *ignore}
    problems: list[str] = []
    client_methods: dict[str, Any] = {}
    client_bases = {cls for cls in client_cls.__mro__ if cls is not object}
    for base in client_cls.__mro__:
        if base is object:
            continue
        for name, member in vars(base).items():
            if name in client_methods or name.startswith("_") or name in skip or not callable(member):
                continue
            client_methods[name] = member

    for name, member in sorted(client_methods.items()):
        double_member = getattr(double_cls, name, None)
        if double_member is None or not callable(double_member):
            problems.append(f"{double_cls.__name__} is missing method {name!r} from {client_cls.__name__}")
            continue
        owner = next((cls for cls in double_cls.__mro__ if name in cls.__dict__), None)
        if owner is None or owner in client_bases:
            problems.append(
                f"{double_cls.__name__} inherits {name!r} from {client_cls.__name__} instead of implementing it"
            )
            continue
        expected_params = [
            (p.name, p.kind, p.default is inspect.Parameter.empty)
            for p in inspect.signature(member).parameters.values()
            if p.name != "self"
        ]
        actual_params = [
            (p.name, p.kind, p.default is inspect.Parameter.empty)
            for p in inspect.signature(double_member).parameters.values()
            if p.name != "self"
        ]
        if expected_params != actual_params:
            problems.append(
                f"{double_cls.__name__}.{name} parameters {actual_params} do not match "
                f"{client_cls.__name__}.{name} parameters {expected_params}"
            )
    if problems:
        raise AssertionError("Test double drift:\n- " + "\n- ".join(problems))


class FakeModels:
    """A stand-in strata-models service for an app's tests, over real HTTP: the `fake_models` fixture serves `.app` on
    a loopback port and points `STRATA_MODELS_URL` at it, so the app's own calls through `strata_python.clients.models`
    run unchanged. The job and lease endpoints follow the service's steps (queued, running, then done or failed;
    long-poll `?wait=` is accepted and answered at once), so a test sees what the app does with each outcome.

        fake_models.results["ocr"] = {...}            # or a function of the job's params
        fake_models.fail("CUDA out of memory")        # the next job fails (fail(..., role="faces"): the next faces job)
        fake_models.busy = True                       # leases stay queued: the GPU is someone else's
        fake_models.down = True                       # every request is a 503
        assert fake_models.jobs[0]["params"]["lang"] == "eng"

    `running_polls` is how many polls a job answers `running` before it finishes (default 1, as the real service
    usually is when the first poll arrives). A role with no result is refused with a 422, as the service refuses a role
    it does not know. The registry answers each role's model from `.models` (role -> model name). A job records the
    settings it ran with when it starts, as the service does: `options` (`.options[role]`, the role's load options,
    merged with the job's own) and `settings_hash` (a hash of the model and those options, also on the registry's roles),
    so changing `.options` mid-test shows what an app's cache does when the service's settings change."""

    def __init__(self, results: Mapping[str, Result] | None = None, *, running_polls: int = 1) -> None:
        from fastapi import (
            FastAPI,
            Header,
            HTTPException,
            Request,
        )  # here, so importing the fakes does not load FastAPI

        self.results: dict[str, Result] = dict(MODELS_RESULTS if results is None else results)
        self.models: dict[str, str] = {}
        self.options: dict[str, Json] = {}  # role -> the model's load options (the service's models.toml)
        self.running_polls = running_polls
        self.jobs: list[Json] = []  # every job submitted, in order, as the service stored it
        self.leases: list[Json] = []
        self.heartbeats: list[int] = []
        self.released: list[int] = []
        self.busy = False
        self.refuse = False  # a lease request ends at once, without the GPU
        self.choices: dict[
            str, list[Json]
        ] = {}  # role -> the models /api/roles/{role}/models lists (default: just its own)
        self.down = False
        self._failures: list[tuple[str | None, str]] = []
        self._polls: dict[int, int] = {}
        self._named: dict[tuple[object, str], int] = {}  # (app, submit key) -> job id
        self._asked: dict[int, Json] = {}  # job id -> the load options its submit asked for
        app = FastAPI()
        self.app = app

        @app.middleware("http")
        async def unavailable(request: Request, call_next: Callable[[Request], Any]) -> Any:  # pyright: ignore[reportUnusedFunction]
            if self.down:
                from fastapi.responses import JSONResponse

                return JSONResponse({"detail": "starting"}, status_code=503)
            return await call_next(request)

        @app.get("/api/health")
        def health() -> Json:  # pyright: ignore[reportUnusedFunction]
            return {"ok": True, "version": "0-fake", "gpu": None}

        @app.get("/api/registry")
        def registry() -> Json:  # pyright: ignore[reportUnusedFunction]
            return {
                "roles": [{"key": r, "model": self._model(r), "settings_hash": self._hash(r)} for r in self.results]
            }

        @app.get("/api/roles/{role}/models")
        def role_models(role: str) -> Json:  # pyright: ignore[reportUnusedFunction]
            if role not in self.results:
                raise HTTPException(404, f"no role {role!r}")
            default = self._model(role)
            rows = self.choices.get(
                role, [{"key": default, "name": default}]
            )  # an empty list is a role with no callable model
            return {
                "role": role,
                "current": default,
                "models": [
                    {
                        "backend": "fake",
                        "kind": "local",
                        "tier": None,
                        "leaves": False,
                        **r,
                        "current": r["key"] == default,
                    }
                    for r in rows
                ],
            }

        def add(body: Json) -> Json:
            job: Json = {
                **body,
                "id": len(self.jobs) + 1,
                "status": "queued",
                "result": None,
                "error": None,
                "options": None,  # what it runs with, recorded when it starts; the variant asked for is kept apart
                "settings_hash": None,
            }
            self._asked[job["id"]] = cast("Json", body.get("options") or {})
            self.jobs.append(job)
            return job

        def known(role: str) -> None:
            if role not in self.results:
                raise HTTPException(422, f"unknown role {role!r}")

        @app.post("/api/jobs")
        def submit(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            known(str(body.get("role")))
            if body.get("priority", "high") != "high":  # as the service: one job on its own is someone waiting on it
                raise HTTPException(
                    400, "a single job is high priority: queue normal and low work with POST /api/jobs/bulk"
                )
            return dict(add({**body, "priority": "high"}))

        @app.post("/api/jobs/bulk")
        def submit_bulk(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            known(str(body.get("role")))
            items = cast("list[Json]", body.get("items") or [])
            rest = {k: v for k, v in body.items() if k not in ("items", "batch", "keys")}
            batch = body.get("batch")
            named = cast("list[str] | None", body.get("keys"))
            if named is not None and (  # as the service: refused whole, before anything is queued
                len(named) != len(items)
                or len(set(named)) != len(named)
                or not all(0 < len(k) <= 200 and "\x00" not in k for k in named)
            ):
                raise HTTPException(400, "keys is one distinct name of 1 to 200 characters, without NUL, for each item")
            keys: list[str | None] = list(named) if named is not None else [None] * len(items)
            ids: list[int] = []
            for p, key in zip(items, keys, strict=True):  # as the service: one app's name again is the job it has
                have = None if key is None else (rest.get("app"), key)
                if have is not None and have in self._named:
                    ids.append(self._named[have])
                    continue
                job = add({**rest, "params": p, "priority": rest.get("priority") or "normal", "batch": batch})
                if have is not None:
                    self._named[have] = job["id"]
                ids.append(job["id"])
            return {"ids": ids}

        @app.get("/api/jobs/{job_id}")
        def poll(job_id: int, wait: float | None = None) -> Json:  # pyright: ignore[reportUnusedFunction]
            job = self._job(job_id, HTTPException)
            if wait is not None and job["status"] in ("queued", "running"):  # a look without `wait` moves nothing on
                n = self._polls[job_id] = self._polls.get(job_id, 0) + 1
                if job["status"] == "queued":
                    self._start(job)
                if n <= self.running_polls:
                    job["status"] = "running"
                else:
                    self._finish(job)
            return dict(job)

        @app.post("/api/leases")
        def lease(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            row: Json = {**body, "id": len(self.leases) + 1, "status": "cancelled" if self.refuse else "queued"}
            self.leases.append(row)
            return dict(row)

        @app.get("/api/leases/{lease_id}")
        def lease_poll(lease_id: int, wait: float = 0) -> Json:  # pyright: ignore[reportUnusedFunction]
            row = self._lease(lease_id, HTTPException)
            if row["status"] == "queued" and not self.busy:
                row["status"] = "running"
            return dict(row)

        @app.post("/api/leases/{lease_id}/heartbeat")
        def beat(lease_id: int) -> Json:  # pyright: ignore[reportUnusedFunction]
            self._lease(lease_id, HTTPException)
            self.heartbeats.append(lease_id)
            return {"ok": True}

        @app.delete("/api/leases/{lease_id}")
        def release(lease_id: int) -> Json:  # pyright: ignore[reportUnusedFunction]
            self._lease(lease_id, HTTPException)["status"] = "done"
            self.released.append(lease_id)
            return {"ok": True}

        @app.post("/v1/chat/completions")
        def chat_completions(  # pyright: ignore[reportUnusedFunction]
            body: Json,
            x_strata_app: str | None = Header(default=None),
            x_strata_priority: str | None = Header(default=None),
            x_strata_run_id: str | None = Header(default=None),
        ) -> Json:
            known("chat")
            job = add(
                {
                    "role": "chat",
                    "app": x_strata_app or "openai-client",
                    "priority": x_strata_priority or "high",
                    "run_id": x_strata_run_id,
                    "model": body.get("model"),
                    "params": body,
                }
            )
            self._start(job)
            self._finish(job)
            if job["status"] == "failed":
                raise HTTPException(400, str(job.get("error") or "chat failed"))
            res = cast("Json", job["result"] or {})
            if "choices" in res:
                return res
            raw_calls = cast("list[Json]", res.get("tool_calls") or [])
            oai_calls = [
                {
                    "id": str(tc.get("id") or f"call_{i}"),
                    "type": "function",
                    "function": {
                        "name": str(tc.get("name") or ""),
                        "arguments": json.dumps(tc.get("arguments") or {}),
                    },
                }
                for i, tc in enumerate(raw_calls)
            ]
            msg: Json = {"role": "assistant", "content": str(res.get("text") or "")}
            if oai_calls:
                msg["tool_calls"] = oai_calls
            u = cast("Json", res.get("usage") or res)
            t_in = int(u.get("tokens_in", 0) or 0)
            t_out = int(u.get("tokens_out", 0) or 0)
            return {
                "id": f"chatcmpl-{job['id']}",
                "object": "chat.completion",
                "model": str(res.get("resolved_model") or res.get("model") or job.get("model") or "fake-chat"),
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": "tool_calls" if oai_calls else str(res.get("stop_reason") or "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": t_in,
                    "completion_tokens": t_out,
                    "total_tokens": t_in + t_out,
                    "cache_read_input_tokens": int(u.get("cache_read", 0) or 0),
                    "cache_creation_input_tokens": int(u.get("cache_write", 0) or 0),
                    "cost_usd": float(u.get("cost_usd", 0.0) or 0.0),
                },
            }

        self.faces = FakeFaceStore(app)

    def fail(self, error: str = "the model failed", *, role: str | None = None) -> FakeModels:
        """The next job (of `role`, when given) fails with `error`. Calls queue up: each failure is used once."""
        self._failures.append((role, error))
        return self

    def _model(self, role: str, model: object = None) -> str:
        return str(model) if model else self.models.get(role, f"fake-{role}")

    def _hash(self, role: str, model: object = None, asked: Json | None = None) -> str:
        import hashlib

        options = {**self.options.get(role, {}), **(asked or {})}
        text = json.dumps([self._model(role, model), options], sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def _start(self, job: Json) -> None:
        role, asked = str(job["role"]), self._asked.get(int(job["id"]), {})
        job.update(
            model=self._model(role, job.get("model")),
            options={**self.options.get(role, {}), **asked},
            settings_hash=self._hash(role, job.get("model"), asked),
        )

    def _finish(self, job: Json) -> None:
        for i, (role, error) in enumerate(self._failures):
            if role is None or role == job["role"]:
                del self._failures[i]
                job.update(status="failed", error=error)
                return
        result = self.results[job["role"]]
        job.update(status="done", result=result(dict(job["params"] or {})) if callable(result) else result)

    def _job(self, job_id: int, error: Callable[[int, str], Exception]) -> Json:
        if not 1 <= job_id <= len(self.jobs):
            raise error(404, f"no job {job_id}")
        return self.jobs[job_id - 1]

    def _lease(self, lease_id: int, error: Callable[[int, str], Exception]) -> Json:
        if not 1 <= lease_id <= len(self.leases):
            raise error(404, f"no lease {lease_id}")
        return self.leases[lease_id - 1]


class FakeFaceStore:
    """The part of strata-models' face store an app's tests reach (`FakeModels.faces`, on the same loopback server):
    pictures indexed with the faces the app found (`faces=`; a picture with none asks the service to detect, which the
    fake does not, so it stores none), the list of pictures by app and tag, decisions (`assign`, undone by batch),
    people, opt-in tags, crops (a tiny PNG), and `group-tracks` (tracks whose embeddings are within `threshold` of the
    group's first, never two `apart`, with the person `suggest` names for any of its keys; a track whose `faces` are all
    in `hidden` is answered hidden, as the service does for faces under its bar). Enough for an app to name
    people and read the names back; the service's own suite tests the real store.

        fake_models.faces.suggest["t3"] = 4               # group-tracks suggests person 4 for the group holding t3
        fake_models.faces.identities                       # id -> {"id", "name", ...}"""

    def __init__(self, app: Any) -> None:
        from fastapi import HTTPException
        from fastapi.responses import Response

        self.images: dict[int, Json] = {}
        self.identities: dict[int, Json] = {}
        self.embeddings: dict[tuple[int, str], Json] = {}
        self.ages: dict[int, list[Json]] = {}
        # face id -> its newest decision not undone (person, status, batch), as the real store reads it
        self.decisions: dict[int, tuple[int | None, str, int]] = {}
        self.batches: dict[int, list[int]] = {}  # batch not undone -> the face ids it decided
        self._history: dict[
            int, list[tuple[int | None, str, int]]
        ] = {}  # face id -> every decision not undone, oldest first
        self._batch = 0  # batch ids are never reused, as the real store's are not
        self.tags: dict[str, bool] = {}
        self.shared: set[str] = set()  # opt-in tags whose named faces count everywhere (`share_named`)
        self.suggest: dict[str, int] = {}
        self.hidden: set[int] = set()  # face ids under the store's bar (a track of only these is answered `hidden`)
        self._faces = 0

        def missing(what: str) -> Exception:
            return HTTPException(404, f"no such {what}")

        @app.post("/api/faces/images")
        def index(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            app_name, ref = str(body.get("app") or ""), str(body.get("ref") or "")
            if not app_name or not ref:
                raise HTTPException(400, "a picture needs an app and a ref")
            for img in self.images.values():
                if (img["app"], img["ref"]) == (app_name, ref):
                    return self._image(img)
            faces: list[Json] = []
            for f in cast("list[Json]", body.get("faces") or []):
                self._faces += 1
                faces.append({"id": self._faces, "box": [float(x) for x in cast("list[Any]", f["bbox"])], "det_score": f.get("det_score"),
                              "kps": f.get("kps") or [], "pose": f.get("pose") or [], "embedding": f.get("embedding")})  # fmt: skip
            n = len(self.images) + 1
            img: Json = {
                "id": n, "app": app_name, "ref": ref, "path": body.get("path"), "url": body.get("url"),
                "tags": [app_name, *[str(t) for t in cast("list[Any]", body.get("tags") or []) if t != app_name]],
                "width": int(body.get("width") or 0), "height": int(body.get("height") or 0),
                "taken_at": body.get("taken_at"), "capture_type": body.get("capture_type"),
                "taken_precision": body.get("taken_precision"), "taken_source": body.get("taken_source"),
                "faces": faces,
            }  # fmt: skip
            for f in faces:
                f["image_id"] = n
            self.images[n] = img
            return self._image(img)

        @app.get("/api/faces/images")
        def images(
            app: str | None = None,
            ref: str | None = None,
            tag: str | None = None,
            before: int | None = None,
            limit: int = 50,
        ) -> Json:  # pyright: ignore[reportUnusedFunction]
            rows = [i for i in sorted(self.images.values(), key=lambda i: -int(i["id"]))
                    if (app is None or i["app"] == app) and (ref is None or i["ref"] == ref)
                    and (tag is None or tag in i["tags"]) and (before is None or i["id"] < before)][: max(1, min(limit, 500))]  # fmt: skip
            return {
                "items": [self._image(i) for i in rows],
                "next": rows[-1]["id"] if len(rows) >= max(1, min(limit, 500)) else None,
            }

        @app.get("/api/faces/images/{image_id}")
        def image(image_id: int) -> Json:  # pyright: ignore[reportUnusedFunction]
            if image_id not in self.images:
                raise missing("picture")
            return self._image(self.images[image_id])

        @app.get("/api/faces/{face_id}/crop")
        def crop(face_id: int) -> Any:  # pyright: ignore[reportUnusedFunction]
            if self._face(face_id) is None:
                raise missing("face")
            return Response(_PNG, media_type="image/png")

        @app.post("/api/faces/embeddings")
        def save_embeddings(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            model = str(body.get("model") or "")
            if not model:
                raise HTTPException(400, "model is required")
            items = cast("list[Json]", body.get("items") or [])
            for it in items:
                fid = int(it["face_id"])
                if self._face(fid) is None:
                    raise missing("face")
                self.embeddings[(fid, model)] = {
                    "embedding": [float(x) for x in cast("list[Any]", it["embedding"])],
                    "norm": None if it.get("norm") is None else float(it["norm"]),
                    "settings_hash": body.get("settings_hash"),
                }
            return {"model": model, "saved": len(items)}

        @app.post("/api/faces/ages")
        def save_ages(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            items = cast("list[Json]", body.get("items") or [])
            app_name = str(body.get("app") or "")
            for it in items:
                fid = int(it["face_id"])
                if self._face(fid) is None:
                    raise missing("face")
                source = str(it.get("source") or "human")
                if source not in ("human", "model"):
                    raise HTTPException(400, f"unknown age source {source!r}")
                age_val = it.get("age_years")
                if age_val is not None and not (0.0 <= float(age_val) <= 120.0):
                    raise HTTPException(400, "age_years must be in [0, 120]")
                self.ages.setdefault(fid, []).append(
                    {
                        "age_years": None if age_val is None else float(age_val),
                        "age_min": None if it.get("age_min") is None else float(it["age_min"]),
                        "age_max": None if it.get("age_max") is None else float(it["age_max"]),
                        "source": source,
                        "model": it.get("model"),
                        "confidence": None if it.get("confidence") is None else float(it["confidence"]),
                        "app": app_name,
                        "note": it.get("note"),
                    }
                )
            return {"saved": len(items)}

        @app.post("/api/faces/assign")
        def assign(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            ids = [int(f) for f in cast("list[Any]", body.get("face_ids") or [])]
            who = None if body.get("identity_id") is None else int(body["identity_id"])
            status = str(body.get("status") or "confirmed")
            if who is None and status != "rejected":
                raise HTTPException(400, "only a rejection may name no person (the face is not a face)")
            if who is not None and who not in self.identities:
                raise missing("person")
            if any(self._face(f) is None for f in ids):
                raise missing("face")
            self._batch += 1
            batch = self._batch
            self.batches[batch] = ids
            for f in ids:
                self._history.setdefault(f, []).append((who, status, batch))
                self.decisions[f] = (who, status, batch)
            return {"batch": batch}

        @app.post("/api/faces/batches/{batch}/undo")
        def undo(batch: int) -> Json:  # pyright: ignore[reportUnusedFunction]
            # Takes the batch's decisions out of each face's history; a face keeps its newest decision left, so undoing an
            # older batch leaves a later one standing.
            for f in self.batches.pop(batch, []):
                left = [d for d in self._history.get(f, []) if d[2] != batch]
                self._history[f] = left
                if left:
                    self.decisions[f] = left[-1]
                else:
                    self.decisions.pop(f, None)
            return {"ok": True}

        @app.get("/api/identities")
        def people(app: str | None = None, q: str | None = None, app_ref: str | None = None, limit: int = 200) -> Json:  # pyright: ignore[reportUnusedFunction]
            rows = [p for p in self.identities.values() if q is None or q.lower() in str(p.get("name") or "").lower()]
            if app_ref is not None:  # the person an app knows by its own reference (`find_identity`)
                rows = [
                    p
                    for p in rows
                    if app is not None and cast("Json", p["apps"].get(app) or {}).get("app_ref") == app_ref
                ]
            return {"items": [self._person(p) for p in rows[:limit]]}

        @app.post("/api/identities", status_code=201)
        def create(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            p: Json = {"id": len(self.identities) + 1, "name": body.get("name"), "fields": dict(body.get("fields") or {}),
                       "apps": {} if not body.get("app") else {str(body["app"]): {"fields": dict(body.get("app_fields") or {}), "app_ref": body.get("app_ref")}}}  # fmt: skip
            self.identities[p["id"]] = p
            return self._person(p)

        @app.get("/api/identities/{identity_id}")
        def person(identity_id: int) -> Json:  # pyright: ignore[reportUnusedFunction]
            if identity_id not in self.identities:
                raise missing("person")
            return self._person(self.identities[identity_id])

        @app.post("/api/identities/{identity_id}/references")
        def select_refs(identity_id: int, body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            from strata_python.clients.faces import face_geometry

            if identity_id not in self.identities:
                raise missing("person")
            p = self.identities[identity_id]
            fields = cast("Json", p.get("fields") or {})
            consent = cast("Json", fields.get("consent") or {})
            target_t = float(body["target_taken_at"]) if body.get("target_taken_at") is not None else None
            if consent.get("allow_compose") is False:
                return {
                    "identity_id": identity_id,
                    "allowed": False,
                    "reason": "consent_disallowed",
                    "references": [],
                    "target_taken_at": target_t,
                }
            k = max(0, int(body.get("k") or 5))
            excl_imgs = {int(i) for i in cast("list[Any]", body.get("exclude_image_ids") or [])}
            excl_refs = {str(r) for r in cast("list[Any]", body.get("exclude_refs") or [])}
            min_iod = float(body["min_iod_px"]) if body.get("min_iod_px") is not None else None
            min_norm = float(body["min_norm"]) if body.get("min_norm") is not None else None
            max_gap = float(body["max_age_gap_years"]) if body.get("max_age_gap_years") is not None else None
            excl_win = float(body["exclude_day_window_s"]) if body.get("exclude_day_window_s") is not None else None
            want_tags = set(cast("list[str]", body["tags"])) if body.get("tags") is not None else None
            inc_tags = set(cast("list[str]", body.get("include") or []))
            cands: list[Json] = []
            for img in self.images.values():
                if int(img["id"]) in excl_imgs or str(img["ref"]) in excl_refs:
                    continue
                img_tags = set(cast("list[str]", img.get("tags") or []))
                if want_tags is not None and not (img_tags & want_tags):
                    continue
                if any(self.tags.get(t) and t not in inc_tags and t not in self.shared for t in img_tags):
                    continue
                taken_at = float(img["taken_at"]) if img.get("taken_at") is not None else None
                if (
                    excl_win is not None
                    and taken_at is not None
                    and target_t is not None
                    and abs(taken_at - target_t) <= excl_win
                ):
                    continue
                gap = (
                    abs(taken_at - target_t) / (365.25 * 86400.0)
                    if taken_at is not None and target_t is not None
                    else None
                )
                if max_gap is not None and (gap is None or gap > max_gap):
                    continue
                for f in cast("list[Json]", img["faces"]):
                    fid = int(f["id"])
                    who, status, _ = self.decisions.get(fid, (None, None, 0))
                    if who != identity_id or status != "confirmed":
                        continue
                    _w, _h, iod = face_geometry(
                        cast("list[float]", f["box"]), cast("list[list[float]]", f.get("kps") or [])
                    )
                    if min_iod is not None and (iod is None or iod < min_iod):
                        continue
                    norms = [
                        float(v["norm"])
                        for (efid, _m), v in self.embeddings.items()
                        if efid == fid and v.get("norm") is not None
                    ]
                    norm = max(norms) if norms else None
                    if min_norm is not None and (norm is None or norm < min_norm):
                        continue
                    score = (iod or 40.0) * ((norm or 20.0) / 20.0) / (1.0 + (gap or 0.0))
                    cands.append(
                        {
                            "face_id": fid,
                            "image_id": int(img["id"]),
                            "path": img.get("path"),
                            "taken_at": taken_at,
                            "age_gap_years": gap,
                            "norm": norm,
                            "iod_px": iod,
                            "score": score,
                            "weight": 0.0,
                            "pose": list(cast("list[Any]", f.get("pose") or [])),
                            "box": list(cast("list[Any]", f["box"])),
                            "kps": list(cast("list[Any]", f.get("kps") or [])),
                        }
                    )
            cands.sort(key=lambda r: float(r["score"]), reverse=True)
            picked = cands[:k]
            total = sum(float(r["score"]) for r in picked) or 1.0
            for r in picked:
                r["weight"] = float(r["score"]) / total
            return {
                "identity_id": identity_id,
                "allowed": True,
                "reason": None,
                "references": picked,
                "target_taken_at": target_t,
            }

        @app.put("/api/faces/tags/{tag}")
        def set_tag(tag: str, body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            self.tags[tag] = bool(body.get("opt_in"))
            if body.get("share_named") is not None:
                (self.shared.add if body["share_named"] else self.shared.discard)(tag)
            return {"tag": tag, "opt_in": self.tags[tag], "share_named": tag in self.shared}

        @app.post("/api/faces/group-tracks")
        def group(body: Json) -> Json:  # pyright: ignore[reportUnusedFunction]
            tracks = cast("list[Json]", body.get("tracks") or [])
            hidden = [
                str(t["key"]) for t in tracks if t.get("faces") and set(cast("list[int]", t["faces"])) <= self.hidden
            ]
            tracks = [t for t in tracks if str(t["key"]) not in hidden]
            keys = [str(t["key"]) for t in tracks]
            if len(set(keys)) != len(keys):
                raise HTTPException(400, "every track needs a key of its own")
            apart = {frozenset((str(a), str(b))) for a, b in cast("list[list[Any]]", body.get("apart") or [])}
            near = 1 - float(body.get("threshold") or 0.55)
            groups: list[list[Json]] = []
            for t in tracks:
                for g in groups:
                    if _cos(g[0]["embedding"], t["embedding"]) >= near and not any(
                        frozenset((str(o["key"]), str(t["key"]))) in apart for o in g
                    ):
                        g.append(t)
                        break
                else:
                    groups.append([t])
            out: list[Json] = []
            for g in sorted(groups, key=lambda g: -len(g)):
                ks = [str(t["key"]) for t in g]
                who = next((self.suggest[k] for k in ks if k in self.suggest), None)
                hint = (
                    None
                    if who is None
                    else {"identity_id": who, "name": self.identities.get(who, {}).get("name"), "share": 1.0}
                )
                out.append({"tracks": ks, "size": len(ks), "suggested": hint})
            return {"model": "fake-faces", "groups": out, "hidden": hidden}

    def _face(self, face_id: int) -> Json | None:
        return next((f for i in self.images.values() for f in i["faces"] if f["id"] == face_id), None)

    def _image(self, img: Json) -> Json:
        from strata_python.clients.faces import face_geometry

        faces: list[Json] = []
        for f in cast("list[Json]", img["faces"]):
            who, status, _ = self.decisions.get(int(f["id"]), (None, None, 0))
            w, h, iod = face_geometry(cast("list[float]", f["box"]), cast("list[list[float]]", f.get("kps") or []))
            faces.append(
                {k: v for k, v in f.items() if k != "embedding"}
                | {"identity_id": who, "status": status, "width_px": w, "height_px": h, "iod_px": iod}
            )
        return {**img, "faces": faces}

    def _person(self, p: Json) -> Json:
        confirmed = sum(1 for who, st, _ in self.decisions.values() if who == p["id"] and st == "confirmed")
        suggested = sum(1 for who, st, _ in self.decisions.values() if who == p["id"] and st == "suggested")
        return {**p, "global_fields": p["fields"], "merged_into": None, "faces": confirmed, "suggested": suggested}


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# A 1x1 grey PNG: the fake's face crops.
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108000000003a7e9b550000000a49444154789c636800000082008177cd72b6"
    "0000000049454e44ae426082"
)


def sine_wav(
    seconds: float = 1.0,
    *,
    rate: int = 16_000,
    width: int = 2,
    channels: int = 1,
    hz: float = 220.0,
    amplitude: float = 0.3,
    lead: float = 0.0,
    tail: float = 0.0,
    noise: float = 0.0,
) -> bytes:
    """A PCM WAV of a tone at `amplitude` (0 to 1; 0 is silence, above 1 is cut at full scale, as an overdriven
    input clips): real bytes an app's upload tests send. `lead` and `tail` are seconds of quiet before and after the
    tone, and `noise` the peak of a white noise under all of it (a room), the same noise on every call."""
    full = (1 << (8 * width - 1)) - 1
    rng = random.Random(0)  # noqa: S311 - a test signal, not a secret
    frames = bytearray()
    start, end = round(lead * rate), round((lead + seconds) * rate)
    for i in range(end + round(tail * rate)):
        tone = amplitude * math.sin(2 * math.pi * hz * (i - start) / rate) if start <= i < end else 0.0
        v = round(full * max(-1.0, min(1.0, tone + (noise * rng.uniform(-1, 1) if noise else 0.0))))
        sample = struct.pack("<i", v)[:width] if width > 1 else struct.pack("<B", v + 128)
        frames += sample * channels
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return out.getvalue()


def tiny_picture(
    path: str | os.PathLike[str], size: tuple[int, int] = (64, 48), colour: tuple[int, int, int] = (200, 30, 30)
) -> str:
    """Write a picture of one `colour` in the format its extension names (`.heic`, `.avif`, `.jxl`, `.webp`, `.png`...),
    with the `images` readers registered. It is encoded in a child process, because libheif's x265 encoder lowers the
    priority of the threads it starts (nice 10), and on macOS a thread's nice is the whole process's: a HEIC saved in
    a test run left pytest at nice 19, and every child it started after that inherited it."""
    code = (
        "import sys\n"
        "from PIL import Image\n"
        "from strata_python import images\n"
        "images.extensions()\n"
        "w, h, r, g, b = (int(v) for v in sys.argv[2:])\n"
        "Image.new('RGB', (w, h), (r, g, b)).save(sys.argv[1])\n"
    )
    argv = [sys.executable, "-c", code, os.fspath(path), *map(str, (*size, *colour))]
    subprocess.run(argv, check=True, capture_output=True)  # noqa: S603 (this interpreter, our own code)
    return os.fspath(path)


def tiny_dng(
    path: str | os.PathLike[str],
    size: tuple[int, int] = (64, 48),
    *,
    orientation: int = 1,
    top: tuple[int, int, int] = (65535, 0, 0),
    bottom: tuple[int, int, int] = (0, 0, 65535),
) -> str:
    """Write a camera raw file no camera made: a linear-raw DNG (16-bit RGB, one strip, the tags LibRaw asks for)
    whose top half is `top` and bottom half `bottom`, stored with the EXIF `orientation` given. Real raw files are
    tens of megabytes and their makers' formats closed; this is enough to see a raw file read, developed and turned."""
    import struct

    w, h = size

    def row(c: tuple[int, int, int]) -> bytes:
        return struct.pack("<3H", *c) * w

    data = row(top) * (h // 2) + row(bottom) * (h - h // 2)
    name = b"strata test\0"
    short, long_, byte, ascii_, srational = 3, 4, 1, 2, 10
    # (tag, type, count, value): an int, bytes kept in the entry or after it, or a placeholder filled in below.
    tags: list[tuple[int, int, int, int | bytes]] = [
        (254, long_, 1, 0), (256, long_, 1, w), (257, long_, 1, h), (258, short, 3, struct.pack("<3H", 16, 16, 16)),
        (259, short, 1, 1), (262, short, 1, 34892), (271, ascii_, len(name), name), (272, ascii_, len(name), name),
        (273, long_, 1, 0), (274, short, 1, orientation), (277, short, 1, 3), (278, long_, 1, h),
        (279, long_, 1, len(data)), (284, short, 1, 1), (50706, byte, 4, bytes([1, 4, 0, 0])),
        (50708, ascii_, len(name), name), (50717, long_, 1, 65535),
        (50721, srational, 9, struct.pack("<18i", *[v for i in range(9) for v in ((1, 1) if i % 4 == 0 else (0, 1))])),
    ]  # fmt: skip
    after = 8 + 2 + len(tags) * 12 + 4
    big = sum(len(v) + len(v) % 2 for _, _, _, v in tags if isinstance(v, bytes) and len(v) > 4)
    tags = [(t, ty, n, after + big if t == 273 else v) for t, ty, n, v in tags]  # the strip follows the long values
    blobs, entries = b"", b""
    for tag, typ, count, value in tags:
        if isinstance(value, bytes) and len(value) > 4:
            entries += struct.pack("<HHII", tag, typ, count, after + len(blobs))
            blobs += value + b"\0" * (len(value) % 2)
        elif isinstance(value, bytes):
            entries += struct.pack("<HHI", tag, typ, count) + value.ljust(4, b"\0")
        elif typ == short:
            entries += struct.pack("<HHIHH", tag, typ, count, value, 0)
        else:
            entries += struct.pack("<HHII", tag, typ, count, value)
    out = b"II*\0" + struct.pack("<IH", 8, len(tags)) + entries + struct.pack("<I", 0) + blobs + data
    with open(path, "wb") as f:
        f.write(out)
    return os.fspath(path)
