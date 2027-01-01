"""strata_python.clients.models against the shared stand-in strata-models (strata_python.testing.FakeModels) over real
HTTP: the same endpoints, the same long-poll and lease steps, results in the service's own shapes (copied from its
runtimes). strata-models tests the client against its real API in its own suite."""

import os
import warnings

import pytest

from strata_python.clients import models as sm
from strata_python.mix import MixError
from strata_python.testing import MODELS_RESULTS as RESULTS
from strata_python.testing import FakeModels

OCR, TRANSCRIPT, FACES, SPEECH = RESULTS["ocr"], RESULTS["transcribe"], RESULTS["faces"], RESULTS["speak"]
ANSWER, IMAGE, EMBED, FACE_KIND = (
    RESULTS["vision-language"],
    RESULTS["image-generate"],
    RESULTS["image-embed"],
    RESULTS["face-kind"],
)
CLEAN, QUALITY, VIDEO = RESULTS["denoise-audio"], RESULTS["audio-quality"], RESULTS["video-enhance"]


@pytest.fixture
def service(fake_models: FakeModels) -> FakeModels:
    return fake_models


def test_run_and_the_shortcuts_send_what_the_service_expects(service, tmp_path):
    assert sm.available()
    assert sm.ocr("page.png", app="strata-scan", pdf="out.pdf", lang="eng") == OCR
    job = service.jobs[0]
    assert (job["role"], job["app"], job["priority"], job["params"]["lang"]) == ("ocr", "strata-scan", "normal", "eng")
    assert job["params"]["path"].endswith("page.png") and job["params"]["pdf"].endswith("out.pdf")  # noqa: PT018
    sm.transcribe("a.wav", app="strata-360", clip=(1, 2), priority="high")
    assert (service.jobs[1]["params"]["clip"], service.jobs[1]["priority"]) == ([1, 2], "high")
    sm.faces(None, app="bright-horizons", paths=["a.jpg"])
    assert service.jobs[2]["params"]["paths"][0].endswith("a.jpg")
    voice = tmp_path / "ref.wav"
    voice.write_bytes(b"")
    sm.speak("hi", app="x", voice=str(voice))
    assert service.jobs[3]["params"] == {"voice": str(voice), "text": "hi"}
    service.models["faces"] = "buffalo_l"
    assert sm.role_model("faces") == "buffalo_l"
    assert sm.role_model("nope") is None


def test_typed_results():
    page = sm.OcrPage.from_json(OCR)
    assert (page.width, page.lines[0].words[0].box, page.lines[0].block, page.pdf) == (
        1200,
        (100, 80, 200, 40),
        1,
        "/out/p.pdf",
    )
    assert page.raw["psm"] == 3  # kept, though the class has no field for it
    t = sm.Transcript.from_json(TRANSCRIPT)
    assert (t.text, t.segments[0].words[0].probability, t.segments[1].words) == ("Hello world.", 0.9, [])
    f = sm.Faces.from_json(FACES)
    assert (f.faces[0].det_score, f.faces[0].kps[0], f.faces[1].embedding, f.faces[1].det_score) == (
        0.87,
        [5.0, 6.0],
        [],
        None,
    )
    assert [x.width for x in sm.Faces.many({"images": [FACES, FACES]})] == [640, 640]
    s = sm.Speech.from_json(SPEECH)
    assert (s.path, s.sample_rate, s.voice, s.raw["speech_s"]) == ("/out/s.wav", 24000, "af_heart", 2.1)


def test_failures(service, monkeypatch):
    service.fail("CUDA out of memory")
    with pytest.raises(sm.JobFailed, match="CUDA out of memory") as e:
        sm.run("faces", {}, app="x")
    assert e.value.job is not None
    assert e.value.job["status"] == "failed"
    assert sm.wait_job(1)["status"] == "failed"
    with pytest.raises(sm.JobFailed, match="unknown role"):
        sm.submit("nope", None, app="x")
    service.down = True
    with pytest.raises(sm.Unavailable, match="answered 503"):
        sm.run("faces", {}, app="x")
    service.down = False
    monkeypatch.setenv("STRATA_MODELS_URL", "http://127.0.0.1:9")  # the discard port: nothing listens
    assert not sm.available(timeout=1)
    with pytest.raises(sm.Unavailable, match="not reachable"):
        sm.run("faces", {}, app="x")


def test_wait_times_out(service):
    jid = sm.submit("faces", {}, app="x")["id"]
    with pytest.raises(TimeoutError, match="still running"):
        sm.wait(jid, timeout=0)


def test_gpu_lease_heartbeats_and_releases(service):
    with sm.gpu_lease("strata-stills", vram_gb=4, ttl_s=3, note="arena") as lease:
        assert lease is not None
        assert service.leases[lease.id - 1]["vram_gb"] == 4
        assert lease.job["status"] == "running"
        lease._stop.wait(1.3)  # the heartbeat thread beats every ttl/3 (at least 1 s)
    assert lease.id in service.heartbeats
    assert service.released == [lease.id]


def test_gpu_lease_without_the_service(monkeypatch):
    monkeypatch.setenv("STRATA_MODELS_URL", "http://127.0.0.1:9")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with sm.gpu_lease("x") as lease:
            assert lease is None
    assert "without a lease" in str(caught[0].message)
    with pytest.raises(sm.Unavailable), sm.gpu_lease("x", required=True):
        pass


def test_acquire_times_out_and_withdraws(service):
    service.busy = True
    with pytest.raises(TimeoutError, match="not free"):
        sm.acquire("x", timeout=0.5, ttl_s=0.3)  # a short ttl, so the queued request is kept alive meanwhile
    assert service.released == [1]
    assert 1 in service.heartbeats


def test_a_lease_refused_and_a_finished_job_row(service):
    service.refuse = True
    with pytest.raises(sm.JobFailed, match="lease 1 was cancelled"):
        sm.acquire("x")
    jid = sm.submit("faces", {}, app="x")["id"]
    assert sm.wait_job(jid)["status"] == "done"


def test_every_role_the_service_runs_has_a_result_here():
    assert set(sm.ROLES) == set(RESULTS)


def test_the_other_shortcuts_send_what_the_service_expects(service):
    sm.ask("What is here?", app="strata-stills", image="a.jpg", schema={"type": "object"})
    sm.ask(None, app="x", role="text", preset="image-prompt-bfl", context={"subject": "a kiln"})
    sm.generate_image("a kiln at dusk", app="x", ref_images=["r.png"], seed=7)
    sm.embed("strata-stills", paths=["a.jpg"], texts=["a beach"], array={"path": "p.npz", "bgr": True})
    sm.face_kind("a.jpg", app="strata-stills", boxes=[(1, 2, 30, 40)])
    sm.face_kind(None, app="x", array={"path": "crops.npy"})
    sm.denoise_audio("talk.wav", app="strata-360", clip=(0, 5), lufs=None)
    sm.audio_quality("talk.wav", app="x", reference="clean.wav", metrics=["intrusive"])
    sm.audio_quality("talk.wav", app="x")
    sm.music_analysis("track.mp3", app="strata-tunes")
    sm.enhance_video("tape.mkv", app="strata-tapes", size=[1440, 1080])
    sm.speaker_embeddings([("found.wav", (1, 2.5)), ("take.wav", None)], app="strata-voice")
    jobs = service.jobs
    assert [j["role"] for j in jobs] == [
        "vision-language", "text", "image-generate", "image-embed", "face-kind", "face-kind", "denoise-audio",
        "audio-quality", "audio-quality", "music-analysis", "video-enhance", "speaker-embedding",
    ]  # fmt: skip
    p = [j["params"] for j in jobs]
    assert p[0]["prompt"] == "What is here?"
    assert p[0]["image"].endswith("a.jpg")
    assert p[0]["image"] != "a.jpg"  # made absolute: the service resolves paths from its own folder
    assert "prompt" not in p[1]
    assert p[1]["preset"] == "image-prompt-bfl"
    assert (p[2]["prompt"], p[2]["seed"], p[2]["ref_images"][0].endswith("r.png")) == ("a kiln at dusk", 7, True)
    assert (p[3]["texts"], p[3]["array"]["bgr"], p[3]["array"]["path"].endswith("p.npz")) == (["a beach"], True, True)
    assert p[4]["boxes"] == [[1, 2, 30, 40]]
    assert "boxes" not in p[5]
    assert (p[6]["clip"], p[6]["lufs"]) == ([0, 5], None)
    assert (p[7]["metrics"], p[7]["reference"].endswith("clean.wav")) == (["intrusive"], True)
    assert set(p[8]) == {"path"}
    assert p[9]["path"].endswith("track.mp3")
    assert p[10]["size"] == [1440, 1080]
    found, take = p[11]["items"]
    assert (found["clip"], found["path"].endswith("found.wav"), found["path"] != "found.wav", set(take)) == (
        [1.0, 2.5], True, True, {"path"},
    )  # fmt: skip


def test_the_other_typed_results():
    a = sm.Answer.from_json(ANSWER)
    assert (a.json, a.tokens_in, a.cost_usd, a.raw["peak_vram_mb"]) == ({"scene": "beach"}, 812, None, 7100)
    assert sm.Answer.from_json({"text": "hi", "cost_usd": 0.002, "provider": "claude"}).provider == "claude"
    g = sm.GeneratedImage.from_json(IMAGE)
    assert (g.path, g.seed, g.steps) == ("/out/g.png", 1234, 4)
    e = sm.Embeddings.from_json(EMBED)
    assert (e.images, len(e.texts), e.dim, e.out) == ([[0.6, 0.8]], 2, 2, None)
    to_file = sm.Embeddings.from_json({"out": "/tmp/e.npz", "images": 3, "texts": 0, "dim": 512})
    assert (to_file.images, to_file.out, to_file.raw["images"]) == ([], "/tmp/e.npz", 3)
    k = sm.FaceKinds.from_json(FACE_KIND)
    assert [(f.real, f.kind) for f in k.faces] == [(True, "person"), (False, "statue")]
    assert (k.faces[0].probs["person"], k.head) == (0.97, "trained head.npz")
    c = sm.CleanAudio.from_json(CLEAN)
    assert (c.sample_rate, c.lufs_out, c.removed_db) == (48000, -14.0, 6.5)
    q = sm.AudioQuality.from_json(QUALITY)
    assert (q.dnsmos["ovrl"], q.squim["si_sdr"], q.intrusive) == (3.0, 14.2, {})
    sp = sm.SpeakerEmbeddings.from_json(RESULTS["speaker-embedding"])
    assert (sp.embeddings[0], sp.embeddings[1], sp.seconds, sp.dim) == ([0.6, 0.8], None, [3.2, 0.3, 30.0], 2)
    assert sm.SpeakerEmbeddings.from_json({}).embeddings == []
    v = sm.EnhancedVideo.from_json(VIDEO)
    assert (v.fps, v.frames, v.crops[0].box, v.crops[0].stills, v.quality["skipped"]) == (
        50.0, 400, (100, 50, 80, 80), ["/out/v-face-3.png"], "no numpy",
    )  # fmt: skip


def test_a_result_with_what_made_it_and_the_settings_a_cache_keys_on(service):
    service.models["shot-boundaries"] = "scene-score"
    service.results["shot-boundaries"] = {"cuts": []}
    service.options["shot-boundaries"] = {"threshold": 0.3}
    now = sm.role_settings("shot-boundaries")
    assert now is not None
    assert (now.model, len(now.settings_hash or "")) == ("scene-score", 12)
    result, p = sm.run_with_provenance("shot-boundaries", {"path": "/v.mp4"}, app="strata-reels")
    assert result == {"cuts": []}
    assert p == sm.Provenance("scene-score", {"threshold": 0.3}, now.settings_hash, p.job_id)
    assert service.jobs[p.job_id - 1]["settings_hash"] == now.settings_hash
    service.options["shot-boundaries"] = {"threshold": 0.4}  # the service's models.toml changed, the key did not
    later = sm.role_settings("shot-boundaries")
    assert later is not None
    assert later.model == now.model
    assert later.settings_hash != now.settings_hash
    _, q = sm.run_with_provenance("shot-boundaries", {"path": "/v.mp4"}, app="strata-reels")
    assert (q.options, q.settings_hash) == ({"threshold": 0.4}, later.settings_hash)
    job = sm.submit("shot-boundaries", {}, app="evals", options={"width": 320})
    assert (job["options"], job["settings_hash"]) == (None, None)  # recorded when it starts
    assert sm.Provenance.from_job(sm.wait_job(job["id"])).options == {"threshold": 0.4, "width": 320}
    assert sm.role_settings("nope") is None


def test_provenance_from_a_row_of_an_older_service():
    p = sm.Provenance.from_job({"id": 7, "model": "buffalo_l", "status": "done"})
    assert p == sm.Provenance("buffalo_l", None, None, 7)


def test_shot_boundaries_sends_an_absolute_path_and_reads_typed(service):
    sm.shot_boundaries("tape.mkv", app="strata-reels", priority="low", clip=(0, 60), scores=True)
    job = service.jobs[0]
    assert (job["role"], job["priority"], job["params"]["clip"], job["params"]["scores"]) == (
        "shot-boundaries", "low", [0, 60], True,
    )  # fmt: skip
    assert job["params"]["path"].endswith("tape.mkv")
    assert job["params"]["path"] != "tape.mkv"
    s = sm.Shots.from_json(RESULTS["shot-boundaries"])
    assert (s.cuts[0], s.shots[-1], s.black, s.fps, s.frames) == (
        sm.Cut(4.0, 100, 0.82), sm.Stretch(9.36, 12.0), [sm.Stretch(3.6, 4.0)], 25.0, 300,
    )  # fmt: skip
    assert (s.threshold, s.min_shot_s, s.scores, s.model, s.raw["width"]) == (0.3, 0.6, [], "ffmpeg-scene-score", 160)
    bare = sm.Shots.from_json({"cuts": [], "shots": [], "scores": [0.1, 0.9]})
    assert (bare.black, bare.fps, bare.scores) == ([], None, [0.1, 0.9])


def test_diarize_sends_an_absolute_path_and_reads_typed(service):
    sm.diarize("tape.mkv", app="strata-reels", model="nemotron-3-diarization", clip=(650, 1250), tracks=True)
    job = service.jobs[0]
    assert (job["role"], job["model"], job["params"]["clip"], job["params"]["tracks"]) == (
        "diarize", "nemotron-3-diarization", [650.0, 1250.0], True,
    )  # fmt: skip
    assert job["params"]["path"].endswith("tape.mkv")
    assert job["params"]["path"] != "tape.mkv"
    d = sm.Diarization.from_json(RESULTS["diarize"])
    assert (d.turns[1], d.voices[0]) == (sm.SpeakerTurn(1.8, 4.0, "S2"), sm.Voice("S1", 3.1, 2, 0.5))
    assert (d.speech_s, d.overlap_s, d.clip, d.tracks[1], d.model) == (
        5.3, 0.2, None, sm.VoiceTrack("S2", "/out/tape-S2.flac"), "pyannote/speaker-diarization-community-1",
    )  # fmt: skip
    bare = sm.Diarization.from_json({"turns": [], "clip": [1, 2]})
    assert (bare.voices, bare.tracks, bare.clip, bare.duration) == ([], [], (1.0, 2.0), None)


def test_normal_and_low_work_is_queued_in_bulk_and_only_high_alone(service):
    sm.submit("faces", {"path": "/a.jpg"}, app="x", priority="high")
    sm.submit("faces", {"path": "/b.jpg"}, app="x", priority="low")
    assert [(j["priority"], j.get("batch", "single")) for j in service.jobs] == [
        ("high", "single"),
        ("low", None),
    ]
    with pytest.raises(sm.JobFailed, match="jobs/bulk"):
        sm.request("POST", "/api/jobs", {"role": "faces", "app": "x", "priority": "normal"})
    ids = sm.submit_many("faces", [{"path": "/c.jpg"}, None], app="x", batch=False)
    assert ids == [3, 4]
    assert [(j["params"], j["batch"]) for j in service.jobs[2:]] == [({"path": "/c.jpg"}, False), ({}, False)]
    service.fail("CUDA out of memory")
    out = sm.run_many("faces", [{}, {}], app="x", timeout=5)
    assert isinstance(out[0], sm.JobFailed)
    assert out[1] == FACES
    with pytest.raises(sm.JobFailed, match="unknown role"):
        sm.submit_many("nope", [{}], app="x")


TRACKS = {
    "tracks": [
        {
            "id": 1, "shot": 0, "start": 0.4, "end": 3.2, "faces": 28, "quality": 0.61, "embedding": [0.6, 0.8],
            "boxes": [[0.4, 10, 20, 50, 70, 0.9]],
            "stills": [{"time": 1.2, "bbox": [10, 20, 50, 70], "det_score": 0.93, "quality": 0.7, "embedding": [0.6, 0.8],
                        "image": "/out/t1-1.200.jpg", "kps": [[20, 30]], "pose": [1, 2, 3]}],
        },
        {"id": 2, "start": 1.0, "end": 2.0, "embedding": [1, 0]},
    ],
    "together": [[1, 2]], "width": 720, "height": 576, "fps": 10, "duration": 60.0, "tracker": "byte", "seconds": 41.5,
}  # fmt: skip


def test_face_tracks_sends_absolute_paths_and_reads_typed(service):
    sm.face_tracks("tape.mkv", app="strata-reels", priority="low", cuts=[3.2], out_dir="stills")
    job = service.jobs[-1]
    assert (job["role"], job["priority"], job["params"]["cuts"]) == ("face-tracks", "low", [3.2])
    assert os.path.isabs(job["params"]["path"])
    assert job["params"]["path"].endswith("tape.mkv")
    assert os.path.isabs(job["params"]["out_dir"])
    t = sm.FaceTracks.from_json(TRACKS)
    assert (t.together, t.width, t.height, t.fps, t.tracker) == ([(1, 2)], 720, 576, 10.0, "byte")
    one, two = t.tracks
    assert (one.id, one.shot, one.start, one.end, one.faces, one.quality) == (1, 0, 0.4, 3.2, 28, 0.61)
    assert one.boxes == [[0.4, 10, 20, 50, 70, 0.9]]
    st = one.stills[0]
    assert (st.time, st.bbox, st.det_score, st.image, st.kps, st.pose) == (
        1.2, [10, 20, 50, 70], 0.93, "/out/t1-1.200.jpg", [[20, 30]], [1, 2, 3],
    )  # fmt: skip
    assert (two.shot, two.faces, two.quality, two.stills, two.boxes) == (None, 0, None, [], [])
    assert sm.FaceTracks.from_json({}).tracks == []


def test_chat_sync_headers_tool_calls_and_image_blocks(service):
    img = sm.encode_image_block("image/png", b"PNG")
    assert img == {"type": "image_url", "image_url": {"url": "data:image/png;base64,UE5H"}}
    service.results["chat"] = {
        "text": "Calling tool",
        "tool_calls": [{"id": "tc_1", "name": "crop", "arguments": {"x": 10}}],
        "stop_reason": "tool_calls",
        "resolved_model": "claude-sonnet-5-5-api",
        "usage": {"tokens_in": 400, "tokens_out": 25, "cache_read": 300, "cache_write": 50, "cost_usd": 0.004},
    }
    raw = sm.chat(
        [{"role": "user", "content": [{"type": "text", "text": "inspect"}, img]}],
        app="strata-agent",
        model="claude-sonnet-5-5-api",
        system="You are concise.",
        tools=[{"type": "function", "function": {"name": "crop", "parameters": {"type": "object"}}}],
        tool_choice="auto",
        max_tokens=512,
        reasoning_effort="low",
        run_id=42,
        base_url=sm.url(),
    )
    job = service.jobs[-1]
    assert (job["role"], job["app"], job["priority"], job["run_id"]) == ("chat", "strata-agent", "high", "42")
    assert job["params"]["messages"][0] == {"role": "system", "content": "You are concise."}
    assert job["params"]["max_tokens"] == 512
    assert job["params"]["reasoning_effort"] == "low"
    ans = sm.ChatAnswer.from_json(raw)
    assert (ans.text, ans.stop_reason, ans.model) == ("Calling tool", "tool_calls", "claude-sonnet-5-5-api")
    assert len(ans.tool_calls) == 1
    assert (ans.tool_calls[0].id, ans.tool_calls[0].name, ans.tool_calls[0].arguments) == ("tc_1", "crop", {"x": 10})
    assert (ans.usage.tokens_in, ans.usage.tokens_out, ans.usage.cache_read, ans.usage.cache_write) == (
        400,
        25,
        300,
        50,
    )
    assert ans.usage.cost_usd == pytest.approx(0.004)

    service.fail("prompt is too long: maximum context length exceeded", role="chat")
    with pytest.raises(sm.JobFailed, match="maximum context length"):
        sm.chat([{"role": "user", "content": "hi"}], app="strata-agent")


def test_a_submission_named_twice_is_one_job(service):
    def send(key, app="strata-agent"):
        return sm.chat_submit([{"role": "user", "content": "hi"}], app=app, priority="low", key=key)

    first = send("run 1 turn 0")
    assert send("run 1 turn 0") == first
    assert send("run 1 turn 1") != first
    assert send("run 1 turn 0", app="other") != first
    assert send(None) != send(None)
    assert len(service.jobs) == 5
    three = [{"x": 1}, {"x": 2}, {"x": 3}]  # some names held already, some new: ids come back in the order asked
    ids = sm.submit_many("chat", three, app="strata-agent", priority="low", keys=["new", "run 1 turn 0", "newer"])
    assert ids[1] == first
    assert len(set(ids)) == 3
    assert len(service.jobs) == 7
    assert sm.submit_many("chat", three[:2], app="strata-agent", priority="low", keys=["newer", "new"]) == [
        ids[2],
        ids[0],
    ]
    two = [{"x": 1}, {"x": 2}]
    for bad in (["a"], ["a", "b", "c"], ["a", "a"], ["a", ""], ["a", "k" * 201], ["a", "b\x00"]):
        with pytest.raises(sm.JobFailed, match="keys is one distinct name"):
            sm.submit_many("chat", two, app="strata-agent", priority="low", keys=bad)
    assert len(service.jobs) == 7


def test_chat_submit_and_nonblocking_poll(service):
    job_id = sm.chat_submit(
        [{"role": "user", "content": "batch me"}],
        app="strata-agent",
        model="claude-haiku-5-5-api",
        priority="low",
        batch=True,
        reasoning_effort="medium",
    )
    assert service.jobs[-1]["role"] == "chat"
    assert service.jobs[-1]["priority"] == "low"
    assert service.jobs[-1]["batch"] is True
    assert service.jobs[-1]["params"]["effort"] == "medium"
    assert sm.poll(job_id) is None  # first poll sees running (running_polls=1)
    res = sm.poll(job_id)
    assert res is not None
    ans = sm.ChatAnswer.from_json(res)
    assert (ans.text, ans.model, ans.usage.tokens_in) == ("ok", "claude-haiku-5-5-api", 120)

    service.fail("rate limited", role="chat")
    bad_id = sm.chat_submit([{"role": "user", "content": "fail"}], app="strata-agent")
    assert sm.poll(bad_id) is None
    with pytest.raises(sm.JobFailed, match="rate limited"):
        sm.poll(bad_id)


def test_eval_http_push_helpers():
    import http.server
    import json
    import threading

    seen: list[tuple[str, str, object]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _read_json(self) -> object:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf8")) if n else None

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_PUT(self) -> None:
            body = self._read_json()
            seen.append(("PUT", self.path, body))
            self._send(200, json.dumps({"ok": True, "path": self.path}).encode())

        def do_POST(self) -> None:
            body = self._read_json()
            seen.append(("POST", self.path, body))
            self._send(202, json.dumps({"state": "running", "path": self.path}).encode())

        def do_GET(self) -> None:
            seen.append(("GET", self.path, None))
            if self.path == "/api/evals/demo/report":
                self._send(200, b"# demo\n\nAll good.\n", "text/plain")
            elif self.path == "/api/evals/missing/report":
                self._send(404, json.dumps({"detail": "no experiment"}).encode())
            elif self.path == "/api/evals/broken/report":
                self._send(503, b"not json", "text/plain")
            else:
                self._send(200, json.dumps({"name": "demo"}).encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert sm.put_eval_dataset("ds 1", [{"id": "a", "input": {}}], description="desc", base_url=base)["ok"] is True
        assert sm.put_eval_spec("demo", {"role": "echo"}, base_url=base)["ok"] is True
        assert (
            sm.put_eval_outputs("demo", "arm a", [{"item_id": "a", "output": {"text": "x"}}], base_url=base)["ok"]
            is True
        )
        assert sm.run_eval("demo", candidate="arm a", limit=5, base_url=base)["state"] == "running"
        assert sm.run_eval("demo", base_url=base)["state"] == "running"
        assert sm.get_eval("demo", base_url=base)["name"] == "demo"
        assert sm.get_eval_report("demo", base_url=base).startswith("# demo")

        with pytest.raises(sm.JobFailed, match="no experiment"):
            sm.get_eval_report("missing", base_url=base)
        with pytest.raises(sm.Unavailable, match="503"):
            sm.get_eval_report("broken", base_url=base)
    finally:
        srv.shutdown()
        srv.server_close()

    with pytest.raises(sm.Unavailable):
        sm.get_eval_report("demo", base_url="http://127.0.0.1:1", timeout=0.5)

    assert ("PUT", "/api/evals/datasets/ds%201", {"description": "desc", "items": [{"id": "a", "input": {}}]}) in seen
    assert ("PUT", "/api/evals/demo/outputs/arm%20a", {"records": [{"item_id": "a", "output": {"text": "x"}}]}) in seen
    assert ("POST", "/api/evals/demo/run?candidate=arm+a&limit=5", None) in seen
    assert ("POST", "/api/evals/demo/run", None) in seen


def test_texts_are_embedded_in_batches_one_vector_each_in_order(service):
    service.results["text-embed"] = lambda p: {"vectors": [[float(len(t)), 1.0] for t in p["texts"]]}
    got = sm.embed_text(["a", "bb", "ccc", "dddd", "eeeee"], app="x", batch=2)
    assert got.vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
    assert got.dim == 2
    assert [j["params"]["texts"] for j in service.jobs if j["role"] == "text-embed"] == [
        ["a", "bb"],
        ["ccc", "dddd"],
        ["eeeee"],
    ]
    assert sm.embed_text([], app="x") == sm.TextEmbeddings([], None, 0)
    service.results["text-embed"] = lambda p: {"vectors": [[1.0]]}
    with pytest.raises(sm.JobFailed, match="2 texts without one vector for each"):
        sm.embed_text(["a", "b"], app="x")
    service.results["text-embed"] = lambda p: {"vectors": "none"}
    with pytest.raises(sm.JobFailed, match="1 texts without"):
        sm.embed_text(["a"], app="x")


def test_embedding_batches_are_pinned_to_the_first_model(service):
    def drift(p: dict) -> dict:
        service.models["text-embed"] = "next"  # the service's default moves after the first batch
        return {"vectors": [[1.0] for _ in p["texts"]]}

    service.models["text-embed"] = "first"
    service.results["text-embed"] = drift
    got = sm.embed_text(["a", "b"], app="x", batch=1)
    assert got.model == "first"
    assert [j["model"] for j in service.jobs if j["role"] == "text-embed"] == ["first", "first"]


def test_separate_audio_and_speech_wrappers_and_shapes(service):
    assert "separate-audio" in sm.ROLES
    assert "separate-speech" in sm.ROLES

    raw_a = sm.separate_audio("clip.mkv", app="strata-reels", clip=(1, 11.5), stems=["speech", "music"], out_dir="out")
    sa = sm.SeparatedAudio.from_json(raw_a)
    assert sa.stems["speech"] == "/out/speech.flac"
    assert sa.levels_db["residual"] == -48.0
    assert sa.sample_rate == 48000
    assert sa.model == "bandit-v2-multi"

    raw_s = sm.separate_speech("speech.flac", app="strata-reels", clip=(2, 5), out_dir="out2")
    ss = sm.SeparatedSpeech.from_json(raw_s)
    assert ss.sources == ["/out/src0.flac", "/out/src1.flac"]
    assert ss.mix_level_db == -18.0
    assert ss.source_levels_db == [-20.0, -21.0]
    assert ss.sample_rate == 16000
    assert ss.clip == (1.8, 2.0)
    assert ss.model == "tiger-speech"

    job_a, job_s = service.jobs[0], service.jobs[1]
    assert job_a["role"] == "separate-audio"
    assert job_a["params"]["path"].endswith("clip.mkv")
    assert job_a["params"]["clip"] == [1.0, 11.5]
    assert job_a["params"]["stems"] == ["speech", "music"]
    assert job_a["params"]["out_dir"].endswith("out")
    assert job_s["role"] == "separate-speech"
    assert job_s["params"]["path"].endswith("speech.flac")
    assert job_s["params"]["clip"] == [2.0, 5.0]
    assert job_s["params"]["out_dir"].endswith("out2")


def test_a_role_lists_the_models_an_app_can_pick(service):
    service.models["ocr"] = "tesseract"
    only = sm.role_models("ocr")
    assert only == [sm.RoleModel("tesseract", "tesseract", "fake", "local", None, False, True)]
    service.choices["ocr"] = [
        {"key": "tesseract", "name": "Tesseract"},
        {
            "key": "claude-sonnet",
            "name": "Claude Sonnet",
            "backend": "claude-api",
            "kind": "api",
            "tier": 3,
            "leaves": True,
        },
    ]
    got = sm.role_models("ocr")
    assert [(m.key, m.current, m.leaves, m.tier) for m in got] == [
        ("tesseract", True, False, None),
        ("claude-sonnet", False, True, 3),
    ]
    service.choices["ocr"] = []
    assert sm.role_models("ocr") == []  # none callable: not the default made up
    with pytest.raises(sm.JobFailed, match="no role"):
        sm.role_models("nope")


def test_music_analysis_reads_into_a_mixable_track():
    m = sm.MusicAnalysis.from_json(RESULTS["music-analysis"])
    assert (m.bpm, m.key, m.steady, m.downbeats) == (126.0, "8A", True, [1.0])
    a = m.to_analysis()
    assert (a.bpm, a.lufs, a.start_s, a.end_s) == (126.0, -9.4, 0.9, 212.0)
    pulseless = sm.MusicAnalysis.from_json({**RESULTS["music-analysis"], "bpm": None, "beats": [], "downbeats": []})
    assert pulseless.bpm is None
    with pytest.raises(MixError, match="no steady beat"):
        pulseless.to_analysis()


def test_a_hand_made_music_analysis_converts_without_its_raw_json():
    m = sm.MusicAnalysis(10.0, 120.0, [], [0.5], True, None, 0.0, -14.0, 0.0, [], 0.0, 10.0)
    assert m.raw == {}
    a = m.to_analysis()
    assert (a.bpm, a.energy, a.key) == (120.0, 0.0, None)  # the energy it holds, not a default from re-reading JSON


def test_chat_tool_call_keeps_the_gemini_thought_signature():
    # Gemini 3 400s the next turn when a replayed call lacks the signature it returned, so the typed answer must carry it.
    call = sm.ChatToolCall.from_json({"id": "c1", "name": "crop", "arguments": {}, "thought_signature": "sig=="})
    assert call.thought_signature == "sig=="
    assert sm.ChatToolCall.from_json({"id": "c2", "name": "crop"}).thought_signature is None
