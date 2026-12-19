"""strata_python.clients.faces against a scripted server over real HTTP: each call sends what strata-models' face
store expects (paths, methods, bodies, query strings) and reads its answers into the typed shapes. strata-models
tests the client against its real API in its own suite."""

import pytest

from strata_python.clients import faces as fs
from strata_python.clients import models as sm

FACE = {
    "id": 7,
    "image_id": 3,
    "box": [10, 20, 50, 70],
    "det_score": 0.91,
    "kps": [[1, 2]],
    "pose": [1.0, 2.0, 3.0],
    "identity_id": 4,
    "status": "confirmed",
}
IMAGE = {
    "id": 3,
    "app": "myapp",
    "ref": "p:1",
    "path": "/data/p.jpg",
    "url": None,
    "tags": ["myapp", "kids"],
    "width": 800,
    "height": 600,
    "faces": [FACE],
}
PERSON = {
    "id": 4,
    "name": "Ada",
    "fields": {"name": "Ada", "kind": "child"},
    "global_fields": {},
    "apps": {"myapp": {"fields": {"kind": "child"}, "app_ref": "c1"}},
    "merged_into": None,
    "faces": 12,
}


@pytest.fixture
def server(http_server, monkeypatch):
    monkeypatch.setenv("STRATA_MODELS_URL", http_server.url)
    return http_server


def test_index_and_read_back(server):
    server.route("POST", "/api/faces/images", IMAGE)
    server.route("GET", "/api/faces/images/3", IMAGE)
    server.route("GET", "/api/faces/images", {"items": [IMAGE]})
    img = fs.index("myapp", "p:1", "/data/p.jpg", tags=["kids"], taken_at=1.5)
    body = server.requests[0].json()
    assert body["tags"] == ["kids"]
    assert body["priority"] == "low"
    assert body["faces"] is None
    assert body["taken_at"] == 1.5
    assert (img.id, img.tags, img.faces[0].box, img.faces[0].identity_id, img.faces[0].kps) == (
        3,
        ["myapp", "kids"],
        (10.0, 20.0, 50.0, 70.0),
        4,
        [[1.0, 2.0]],
    )
    assert fs.image(3).ref == "p:1"
    found = fs.find_image("myapp", "p:1")
    assert found is not None
    assert found.path == "/data/p.jpg"
    assert server.requests[-1].query == {"app": ["myapp"], "ref": ["p:1"]}
    fs.index("myapp", "p:2", "/data/q.jpg", faces=[{"box": [1, 2, 3, 4], "embedding": [0.1]}], model="buffalo_l")
    assert server.requests[-1].json()["faces"] == [{"box": [1, 2, 3, 4], "embedding": [0.1]}]


def test_find_image_answers_none_when_missing(server):
    server.route("GET", "/api/faces/images", {"items": []})
    assert fs.find_image("myapp", "nope") is None


def test_search_and_cluster(server):
    server.route(
        "POST", "/api/faces/search", {"hits": [{"face": FACE, "distance": 0.25, "app": "myapp", "ref": "p:1"}]}
    )
    server.route("POST", "/api/faces/cluster", {"clusters": [{"faces": [1, 2, 3], "size": 3}]})
    hits = fs.search(app="myapp", face_id=7, include=["kids"], named=False)
    assert server.requests[0].json() == {
        "app": "myapp",
        "face_id": 7,
        "embedding": None,
        "path": None,
        "k": 20,
        "tags": None,
        "include": ["kids"],
        "named": False,
        "max_distance": None,
    }
    assert (hits[0].face.id, hits[0].distance, hits[0].app) == (7, 0.25, "myapp")
    groups = fs.cluster(app="myapp", tags=["kids"], include=["kids"], min_size=3)
    assert server.requests[1].json()["min_size"] == 3
    assert (groups[0].faces, groups[0].size) == ([1, 2, 3], 3)


def test_identities(server):
    server.route("GET", "/api/identities", {"items": [PERSON]})
    server.route("GET", "/api/identities/4", PERSON)
    server.route("POST", "/api/identities", PERSON)
    server.route("PATCH", "/api/identities/4", PERSON)
    server.route("PUT", "/api/identities/4/apps/my%20app", PERSON)
    server.route("POST", "/api/identities/4/merge", PERSON)
    server.route("POST", "/api/identities/4/unmerge", PERSON)
    server.route("POST", "/api/identities/not-same", {})
    server.route("GET", "/api/identities/merge-suggestions", {"items": [{"a": 4, "b": 9, "distance": 0.3}]})
    people = fs.identities(app="myapp", q="Ad")
    assert server.requests[-1].query == {"app": ["myapp"], "q": ["Ad"], "limit": ["200"]}
    assert (people[0].name, people[0].fields["kind"], people[0].apps["myapp"]["app_ref"], people[0].faces) == (
        "Ada",
        "child",
        "c1",
        12,
    )
    assert fs.identity(4, app="myapp").id == 4
    found = fs.find_identity("myapp", "c1")
    assert found is not None
    assert server.requests[-1].query == {"app": ["myapp"], "app_ref": ["c1"]}
    fs.create_identity(app="myapp", app_fields={"kind": "child"}, app_ref="c1")
    assert server.requests[-1].json() == {
        "name": None,
        "fields": {},
        "app": "myapp",
        "app_fields": {"kind": "child"},
        "app_ref": "c1",
    }
    fs.update_identity(4, name="Ada L", fields={"born": None})
    assert server.requests[-1].json() == {"name": "Ada L", "fields": {"born": None}}
    fs.set_app_fields(4, "my app", {"name": "A"}, app_ref="c1")
    assert server.requests[-1].path == "/api/identities/4/apps/my%20app"
    assert server.requests[-1].json() == {"fields": {"name": "A"}, "app_ref": "c1"}
    fs.merge(4, 9, app="myapp")
    assert server.requests[-1].json() == {"into": 9, "app": "myapp"}
    fs.unmerge(4)
    fs.not_same(4, 9)
    assert server.requests[-1].json() == {"a": 4, "b": 9}
    s = fs.merge_suggestions(limit=5)
    assert (s[0].a, s[0].b, s[0].distance) == (4, 9, 0.3)


def test_check_lists_doubtful_faces(server):
    face = {"id": 7, "image_id": 3, "box": [0, 0, 10, 10], "det_score": 0.9}
    server.route(
        "GET",
        "/api/identities/4/check",
        {
            "items": [
                {**face, "distance": 0.7, "margin": 0.2, "closer_to": 9},
                {**face, "id": 8, "distance": 0.5, "margin": None},
            ]
        },
    )
    got = fs.check(4, limit=2)
    assert server.requests[-1].query == {"limit": ["2"]}
    assert [(g.face.id, g.distance, g.margin, g.closer_to) for g in got] == [(7, 0.7, 0.2, 9), (8, 0.5, None, None)]


def test_assign_undo_tags_and_urls(server):
    server.route("POST", "/api/faces/assign", {"batch": 11})
    server.route("POST", "/api/faces/batches/11/undo", {})
    server.route("PUT", "/api/faces/tags/kids", {})
    server.route("GET", "/api/faces/tags", {"items": [{"tag": "kids", "images": 3, "opt_in": True}]})
    assert fs.assign([7, 8], 4, app="myapp", source="auto", confidence=0.97) == 11
    assert server.requests[0].json() == {
        "face_ids": [7, 8],
        "identity_id": 4,
        "app": "myapp",
        "status": "confirmed",
        "source": "auto",
        "confidence": 0.97,
        "note": None,
    }
    fs.undo(11)
    fs.set_tag("kids", opt_in=True)
    assert server.requests[-1].json() == {"opt_in": True}
    fs.set_tag("kids", opt_in=True, share_named=True)
    assert server.requests[-1].json() == {"opt_in": True, "share_named": True}
    assert fs.tags() == [{"tag": "kids", "images": 3, "opt_in": True}]
    assert fs.crop_url(7, px=96) == f"{server.url}/api/faces/7/crop?px=96&pad=1.6"
    assert fs.picture_url(3) == f"{server.url}/api/faces/images/3/picture"


def test_errors_are_the_models_clients(server):
    server.route("POST", "/api/faces/search", {"detail": "no such face: 99"}, status=404)
    with pytest.raises(sm.JobFailed, match="no such face"):
        fs.search(app="myapp", face_id=99)
    server.route("GET", "/api/faces/images/5", {"detail": "down"}, status=503)
    with pytest.raises(sm.Unavailable):
        fs.image(5)


def test_group_tracks_sends_the_tracks_and_reads_the_groups(server):
    server.route(
        "POST",
        "/api/faces/group-tracks",
        {
            "model": "buffalo_l",
            "groups": [
                {"tracks": ["t1", "t3"], "size": 2, "suggested": {"identity_id": 4, "name": "Ada", "share": 0.8}},
                {"tracks": ["t2"], "size": 1, "suggested": None},
            ],
            "hidden": ["t4"],
        },
    )
    found = fs.group_tracks(
        {"t1": [1, 0], "t2": [0, 1], "t3": [1, 0]},
        app="reels",
        faces={"t1": [5]},
        apart=[("t1", "t2")],
        include=["reels"],
    )
    groups = found.groups
    assert (found.hidden, found.model) == (["t4"], "buffalo_l")
    assert server.requests[0].json() == {
        "app": "reels",
        "tracks": [
            {"key": "t1", "embedding": [1.0, 0.0], "faces": [5]},
            {"key": "t2", "embedding": [0.0, 1.0], "faces": []},
            {"key": "t3", "embedding": [1.0, 0.0], "faces": []},
        ],
        "apart": [["t1", "t2"]],
        "threshold": None,
        "tags": None,
        "include": ["reels"],
        "model": None,
    }
    assert (groups[0].tracks, groups[0].size, groups[0].suggested) == (["t1", "t3"], 2, fs.Suggested(4, "Ada", 0.8))
    assert (groups[1].tracks, groups[1].suggested) == (["t2"], None)


def test_images_reads_every_page(server):
    server.route("GET", "/api/faces/images", {"items": [IMAGE], "next": 3}, once=True)
    server.route("GET", "/api/faces/images", {"items": [dict(IMAGE, id=2)], "next": None}, once=True)
    got = list(fs.images("myapp", tag="myapp:tape", page=1))
    assert [i.id for i in got] == [3, 2]
    assert server.requests[0].query == {"app": ["myapp"], "tag": ["myapp:tape"], "limit": ["1"]}
    assert server.requests[1].query["before"] == ["3"]


def test_index_sends_the_pictures_size_with_faces_found_already(server):
    server.route("POST", "/api/faces/images", IMAGE)
    fs.index("myapp", "p:1", "/data/p.jpg", faces=[{"bbox": [1, 2, 3, 4]}], model="buffalo_l", width=720, height=576)
    body = server.requests[0].json()
    assert (body["width"], body["height"], body["model"], body["faces"]) == (
        720,
        576,
        "buffalo_l",
        [{"bbox": [1, 2, 3, 4]}],
    )


def test_index_sends_capture_metadata_and_reads_geometry(server):
    face_with_eyes = dict(FACE, kps=[[10.0, 20.0], [30.0, 20.0], [20.0, 30.0], [12.0, 40.0], [28.0, 40.0]])
    img_payload = dict(
        IMAGE,
        taken_at=100.0,
        capture_type="scan_print",
        taken_precision="year",
        taken_source="human",
        faces=[face_with_eyes],
    )
    server.route("POST", "/api/faces/images", img_payload)
    img = fs.index(
        "myapp",
        "p:3",
        "/data/p.jpg",
        taken_at=100.0,
        capture_type="scan_print",
        taken_precision="year",
        taken_source="human",
    )
    body = server.requests[0].json()
    assert (body["capture_type"], body["taken_precision"], body["taken_source"]) == ("scan_print", "year", "human")
    assert (img.taken_at, img.capture_type, img.taken_precision, img.taken_source) == (
        100.0,
        "scan_print",
        "year",
        "human",
    )
    f = img.faces[0]
    assert (f.width_px, f.height_px, f.iod_px) == (40.0, 50.0, 20.0)


def test_face_geometry_handles_missing_eyes():
    assert fs.face_geometry([10, 20, 50, 70]) == (40.0, 50.0, None)
    assert fs.face_geometry([10, 20, 50, 70], [[0, 0], [3, 4]]) == (40.0, 50.0, 5.0)
    assert fs.face_geometry([50, 70, 10, 20], [[1, 2]]) == (0.0, 0.0, None)


def test_stored_face_and_indexed_image_preserve_positional_raw_constructor():
    f = fs.StoredFace(7, 3, (1.0, 2.0, 3.0, 4.0), 0.9, [], [], 4, "confirmed", {"extra": 1})
    assert f.raw == {"extra": 1}
    assert (f.width_px, f.height_px, f.iod_px) == (0.0, 0.0, None)
    img = fs.IndexedImage(3, "myapp", "p:1", "/data/p.jpg", None, ["myapp"], 800, 600, [f], {"extra": 2})
    assert img.raw == {"extra": 2}
    assert (img.taken_at, img.capture_type, img.taken_precision, img.taken_source) == (None, None, None, None)


def test_validate_partial_date():
    assert fs.validate_partial_date("1985") == ("1985", "year")
    assert fs.validate_partial_date("1985-06") == ("1985-06", "month")
    assert fs.validate_partial_date("1985-06-15") == ("1985-06-15", "day")
    assert fs.validate_partial_date("1985", "circa") == ("1985", "circa")
    assert fs.validate_partial_date("1985-06", "circa") == ("1985-06", "circa")
    assert fs.validate_partial_date("2000-02-29", "day") == ("2000-02-29", "day")
    for bad_val, bad_prec in [
        ("1985-13", None),
        ("1985-02-29", None),
        ("0000", None),
        ("85", None),
        ("1985", "month"),
        ("1985-06", "day"),
        ("1985", "second"),
    ]:
        with pytest.raises(ValueError, match=r"invalid|out of range|does not match"):
            fs.validate_partial_date(bad_val, bad_prec)


def test_validate_identity_fields():
    cleaned = fs.validate_identity_fields(
        {
            "birth_date": "1985-06",
            "birth_source": "human",
            "death_date": "2024-03-15",
            "death_source": "human",
            "relatives": [
                {"identity_id": 2, "relation": "sibling"},
                {"identity_id": 2, "relation": "sibling"},
                {"identity_id": 3, "relation": "parent"},
            ],
            "consent": {"allow_compose": True},
            "custom": "kept",
        }
    )
    assert cleaned == {
        "birth_date": "1985-06",
        "birth_precision": "month",
        "birth_source": "human",
        "death_date": "2024-03-15",
        "death_precision": "day",
        "death_source": "human",
        "relatives": [{"identity_id": 2, "relation": "sibling"}, {"identity_id": 3, "relation": "parent"}],
        "consent": {"allow_compose": True},
        "custom": "kept",
    }
    # Partial dates in the same year/month/day are allowed when their intervals overlap.
    assert fs.validate_identity_fields({"birth_date": "1950-06-15", "death_date": "1950"}) == {
        "birth_date": "1950-06-15",
        "birth_precision": "day",
        "death_date": "1950",
        "death_precision": "year",
    }
    assert fs.validate_identity_fields({"birth_date": "1950-06-15", "death_date": "1950-06"}) == {
        "birth_date": "1950-06-15",
        "birth_precision": "day",
        "death_date": "1950-06",
        "death_precision": "month",
    }
    assert fs.validate_identity_fields({"birth_date": "1950-06-15", "death_date": "1950-06-15"}) == {
        "birth_date": "1950-06-15",
        "birth_precision": "day",
        "death_date": "1950-06-15",
        "death_precision": "day",
    }
    # Clearing birth_date or death_date removes precision too; None clears optional fields.
    assert (
        fs.validate_identity_fields(
            {
                "birth_date": "",
                "birth_source": "",
                "death_date": "",
                "death_source": "",
                "relatives": None,
                "consent": None,
            }
        )
        == {}
    )
    for bad in [
        {"birth_precision": "year"},
        {"birth_date": 1985},
        {"birth_date": "1985", "birth_precision": 1},
        {"birth_source": "guess"},
        {"death_precision": "year"},
        {"death_date": 2020},
        {"death_date": "2020", "death_precision": 1},
        {"death_source": "guess"},
        {"birth_date": "1950", "death_date": "1949"},
        {"birth_date": "1950-06", "death_date": "1950-05"},
        {"birth_date": "1950-06-15", "death_date": "1950-06-14"},
        {"relatives": "bad"},
        {"relatives": ["bad"]},
        {"relatives": [{"identity_id": 0, "relation": "sibling"}]},
        {"relatives": [{"identity_id": True, "relation": "sibling"}]},
        {"relatives": [{"identity_id": 2, "relation": "cousin"}]},
        {"consent": "yes"},
        {"consent": {"allow_compose": "yes"}},
    ]:
        with pytest.raises(ValueError, match=r"invalid|must be|requires|cannot be before"):
            fs.validate_identity_fields(bad)


def test_save_embeddings_and_face_judge_and_identity_metrics(server, tmp_path):
    server.route("POST", "/api/faces/embeddings", {"model": "adaface-ir101", "saved": 2})
    saved = fs.save_embeddings(
        "adaface-ir101",
        [{"face_id": 1, "embedding": [1.0, 0.0], "norm": 21.0}, {"face_id": 2, "embedding": [0.0, 1.0], "norm": 18.5}],
        settings_hash="h1",
    )
    assert saved == 2
    assert server.requests[0].json() == {
        "model": "adaface-ir101",
        "items": [
            {"face_id": 1, "embedding": [1.0, 0.0], "norm": 21.0},
            {"face_id": 2, "embedding": [0.0, 1.0], "norm": 18.5},
        ],
        "settings_hash": "h1",
    }

    # face_judge client helper + FaceJudgeAnswer shape
    img_path = tmp_path / "face.jpg"
    img_path.write_bytes(b"x")
    server.route("POST", "/api/jobs/bulk", {"ids": [9]})
    server.route(
        "GET",
        "/api/jobs/9",
        {"id": 9, "status": "done", "result": {"dim": 2, "items": [{"embedding": [1.0, 0.0], "norm": 24.0}]}},
    )
    raw = sm.face_judge([{"path": str(img_path), "kps": [[1, 2], [3, 4]]}], app="eval")
    ans = sm.FaceJudgeAnswer.from_json(raw)
    assert (ans.dim, len(ans.items), ans.items[0].embedding, ans.items[0].norm) == (2, 1, [1.0, 0.0], 24.0)

    # D23 untouched-judge identity metrics
    m = fs.face_identity_metrics(
        pred=[1.0, 0.0],
        truth=[0.8, 0.6],
        refs=[[1.0, 0.0], [0.0, 1.0]],
        siblings=[[0.6, 0.8]],
        degraded=[0.0, 1.0],
    )
    assert m.id_truth == pytest.approx(0.8)
    assert m.id_copy == pytest.approx(1.0)
    assert m.sibling_margin == pytest.approx(0.2)
    assert m.id_input == pytest.approx(0.6)
    assert fs.cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="non-empty and equal length"):
        fs.cosine_similarity([1.0], [1.0, 2.0])


def test_face_restore_clients_and_select_references(server, tmp_path):
    inp = tmp_path / "degraded.png"
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    out_p = tmp_path / "restored.png"
    for p in (inp, ref1, ref2):
        p.write_bytes(b"x")

    # face_restore_blind
    server.route("POST", "/api/jobs/bulk", {"ids": [11]})
    server.route(
        "GET",
        "/api/jobs/11",
        {
            "id": 11,
            "status": "done",
            "result": {
                "path": str(out_p),
                "evidence_class": "synthesised",
                "evidence_mask": None,
                "width": 512,
                "height": 512,
                "model": "codeformer",
                "seconds": 0.42,
            },
        },
    )
    blind_raw = sm.face_restore_blind(str(inp), app="reels", out=str(out_p), w=0.5)
    blind = sm.FaceRestoreAnswer.from_json(blind_raw)
    assert blind.path == str(out_p)
    assert blind.evidence_class == "synthesised"
    assert blind.width == 512
    assert blind.model == "codeformer"


def test_face_restore_ref_and_select_references(server, tmp_path):
    inp = tmp_path / "degraded.png"
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    out_p = tmp_path / "restored.png"
    for p in (inp, ref1, ref2):
        p.write_bytes(b"x")

    # face_restore_ref accepts both path strings and reference dicts
    server.route("POST", "/api/jobs/bulk", {"ids": [12]})
    server.route(
        "GET",
        "/api/jobs/12",
        {
            "id": 12,
            "status": "done",
            "result": {
                "path": str(out_p),
                "evidence_class": "identity_supported",
                "evidence_mask": str(tmp_path / "mask.png"),
                "width": 512,
                "height": 512,
                "model": "ref-ldm",
                "seconds": 1.5,
            },
        },
    )
    ref_raw = sm.face_restore_ref(
        str(inp),
        [str(ref1), {"path": str(ref2), "weight": 0.7, "age_gap_years": 1.2}],
        app="reels",
        out=str(out_p),
    )
    ref_ans = sm.FaceRestoreAnswer.from_json(ref_raw)
    assert ref_ans.evidence_class == "identity_supported"
    assert ref_ans.evidence_mask == str(tmp_path / "mask.png")

    # select_references
    server.route(
        "POST",
        "/api/identities/7/references",
        {
            "identity_id": 7,
            "allowed": True,
            "reason": None,
            "target_taken_at": 1_700_000_000.0,
            "references": [
                {
                    "face_id": 101,
                    "image_id": 201,
                    "path": str(ref1),
                    "taken_at": 1_690_000_000.0,
                    "age_gap_years": 0.3,
                    "norm": 23.4,
                    "iod_px": 72.0,
                    "score": 12.5,
                    "weight": 1.0,
                    "pose": [1.0, 2.0, 3.0],
                    "box": [10.0, 20.0, 110.0, 140.0],
                    "kps": [[30.0, 50.0], [80.0, 50.0]],
                }
            ],
        },
    )
    bundle = fs.select_references(
        7,
        target_taken_at=1_700_000_000.0,
        k=5,
        max_age_gap_years=10.0,
        min_iod_px=40.0,
        min_norm=12.0,
        exclude_image_ids=[99],
        exclude_refs=["photo:99"],
        exclude_day_window_s=86400.0,
        tags=["immich"],
        include=["strata-reels"],
    )
    assert bundle.identity_id == 7
    assert bundle.allowed is True
    assert bundle.reason is None
    assert len(bundle.references) == 1
    r0 = bundle.references[0]
    assert r0.face_id == 101
    assert r0.iod_px == 72.0
    assert r0.norm == 23.4
    assert r0.weight == 1.0
    sent = server.requests[-1].json()
    assert sent["k"] == 5
    assert sent["exclude_image_ids"] == [99]
    assert sent["tags"] == ["immich"]


def test_age_at_age_band_and_set_face_ages(server):
    import datetime

    t_2024 = datetime.datetime(2024, 6, 15, tzinfo=datetime.UTC).timestamp()
    assert fs.age_at("2019-06-15", t_2024) == pytest.approx(5.0, abs=0.05)
    assert fs.age_at("2019-06", t_2024) == pytest.approx(5.0, abs=0.05)
    assert fs.age_at("2019", t_2024) == pytest.approx(4.96, abs=0.06)
    # Exact calendar-anniversary transitions (including leap-year spans & leap-day births)
    t_bday_6 = datetime.datetime(2030, 6, 15, tzinfo=datetime.UTC).timestamp()
    assert fs.age_at("2024-06-15", t_bday_6) == 6.0
    assert fs.age_band(fs.age_at("2024-06-15", t_bday_6)) == "6-12"
    t_day_before_6 = datetime.datetime(2024, 6, 14, 12, 0, tzinfo=datetime.UTC).timestamp()
    assert fs.age_at("2018-06-15", t_day_before_6) < 6.0
    assert fs.age_band(fs.age_at("2018-06-15", t_day_before_6)) == "0-5"
    t_leap_1 = datetime.datetime(2021, 2, 28, tzinfo=datetime.UTC).timestamp()
    assert fs.age_at("2020-02-29", t_leap_1) == 1.0
    assert fs.age_at("2030-01-01", t_2024) is None
    assert fs.age_at(None, t_2024) is None
    assert fs.age_at("2019-06-15", None) is None

    assert fs.age_band(0.0) == "0-5"
    assert fs.age_band(5.9) == "0-5"
    assert fs.age_band(6.0) == "6-12"
    assert fs.age_band(15.0) == "13-19"
    assert fs.age_band(35.0) == "20-39"
    assert fs.age_band(55.0) == "40-59"
    assert fs.age_band(72.0) == "60+"
    assert fs.age_band(-1.0) is None
    assert fs.age_band(None) is None

    server.route("POST", "/api/faces/ages", {"saved": 1})
    assert fs.set_face_ages([{"face_id": 42, "age_years": 7.0, "source": "human"}], app="strata-models") == 1
    assert server.requests[-1].json() == {
        "app": "strata-models",
        "items": [{"face_id": 42, "age_years": 7.0, "source": "human"}],
    }
