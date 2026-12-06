"""`github.GitHub` against a real HTTP server on loopback that answers like the GitHub REST API."""

from typing import Any

import pytest

from strata_python.github import GitHub, PullRequest, ReviewLineComment
from strata_python.http import Http, HttpError
from strata_python.http_server import ScriptedServer


def make(server: ScriptedServer, token: str | None = "tok") -> GitHub:  # noqa: S107
    return GitHub(token, api_url=server.url, http=Http("test-agent", min_interval=0))


def pr_json(number: int = 7, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "number": number,
        "title": "Add x",
        "body": "Why x",
        "state": "open",
        "draft": False,
        "merged_at": None,
        "user": {"login": "ada", "type": "User"},
        "head": {"sha": "a" * 40, "ref": "x", "repo": {"full_name": "octo/app"}},
        "base": {"sha": "b" * 40, "ref": "main"},
        "html_url": "https://example.invalid/octo/app/pull/7",
        "updated_at": "2026-12-06T10:00:00Z",
        "additions": 3,
        "deletions": 1,
        "changed_files": 2,
    }
    base.update(over)
    return base


def test_pull_is_typed_and_sends_the_token_and_api_headers(http_server: ScriptedServer) -> None:
    http_server.route("GET", "/repos/octo/app/pulls/7", pr_json())
    pr = make(http_server).pull("octo/app", 7)
    assert (pr.ref, pr.title, pr.author, pr.author_type, pr.head_sha, pr.base_ref) == (
        "octo/app#7",
        "Add x",
        "ada",
        "User",
        "a" * 40,
        "main",
    )
    assert (pr.additions, pr.deletions, pr.changed_files, pr.draft, pr.merged, pr.is_fork) == (
        3,
        1,
        2,
        False,
        False,
        False,
    )
    sent = http_server.requests[0].headers
    assert sent["authorization"] == "Bearer tok"
    assert sent["accept"] == "application/vnd.github+json"
    assert sent["x-github-api-version"] == "2022-11-28"
    assert sent["user-agent"] == "test-agent"


def test_no_token_sends_no_authorization(http_server: ScriptedServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    http_server.route("GET", "/repos/octo/app/pulls/7", pr_json())
    GitHub(api_url=http_server.url, http=Http("t", min_interval=0)).pull("octo/app", 7)
    assert "authorization" not in http_server.requests[0].headers


def test_token_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "from-env")
    assert GitHub().token == "from-env"
    monkeypatch.delenv("GITHUB_TOKEN")
    monkeypatch.setenv("GH_TOKEN", "from-gh")
    assert GitHub().token == "from-gh"


def test_a_fork_and_a_merged_pr_are_recognised(http_server: ScriptedServer) -> None:
    http_server.route(
        "GET",
        "/repos/octo/app/pulls/8",
        pr_json(
            8,
            merged_at="2026-12-01T00:00:00Z",
            head={"sha": "c" * 40, "ref": "f", "repo": {"full_name": "someone/app"}},
            user={"login": "bot[bot]", "type": "Bot"},
        ),
    )
    pr = make(http_server).pull("octo/app", 8)
    assert pr.is_fork
    assert pr.merged
    assert pr.author_type == "Bot"


def test_a_list_is_read_page_by_page_until_a_short_page(http_server: ScriptedServer) -> None:
    http_server.route("GET", "/repos/octo/app/pulls", [pr_json(n) for n in range(100)], once=True)
    http_server.route("GET", "/repos/octo/app/pulls", [pr_json(100)], once=True)
    pulls = make(http_server).pulls("octo/app")
    assert len(pulls) == 101
    pages = [r.query["page"] for r in http_server.requests]
    assert pages == [["1"], ["2"]]
    assert http_server.requests[0].query["per_page"] == ["100"]
    assert http_server.requests[0].query["state"] == ["open"]


def test_max_items_bounds_a_long_list(http_server: ScriptedServer) -> None:
    http_server.route("GET", "/repos/octo/app/pulls", [pr_json(n) for n in range(100)])
    assert len(make(http_server).pulls("octo/app", max_items=5)) == 5
    assert len(http_server.requests) == 1


def test_files_and_comments_and_reviews_are_typed(http_server: ScriptedServer) -> None:
    http_server.route(
        "GET",
        "/repos/octo/app/pulls/7/files",
        [
            {"filename": "a.py", "status": "modified", "additions": 2, "deletions": 1, "patch": "@@ -1 +1 @@"},
            {"filename": "b.png", "status": "renamed", "previous_filename": "old.png", "additions": 0, "deletions": 0},
        ],
    )
    http_server.route(
        "GET",
        "/repos/octo/app/pulls/7/comments",
        [
            {
                "id": 1,
                "pull_request_review_id": 9,
                "user": {"login": "coderabbitai[bot]", "type": "Bot"},
                "path": "a.py",
                "line": 3,
                "original_line": 3,
                "side": "RIGHT",
                "commit_id": "a" * 40,
                "original_commit_id": "a" * 40,
                "body": "Bug",
                "created_at": "t",
            },
            {
                "id": 2,
                "in_reply_to_id": 1,
                "user": None,
                "path": "a.py",
                "line": None,
                "original_line": 3,
                "body": "ok",
            },
        ],
    )
    http_server.route(
        "GET",
        "/repos/octo/app/pulls/7/reviews",
        [{"id": 9, "user": {"login": "r", "type": "User"}, "state": "COMMENTED", "body": "b", "commit_id": "a" * 40}],
    )
    http_server.route("GET", "/repos/octo/app/issues/7/comments", [{"id": 5, "user": {"login": "u"}, "body": "hi"}])
    gh = make(http_server)
    files = gh.files("octo/app", 7)
    assert [(f.path, f.previous_path, f.patch) for f in files] == [
        ("a.py", None, "@@ -1 +1 @@"),
        ("b.png", "old.png", None),
    ]
    first, second = gh.review_comments("octo/app", 7)
    assert (first.author, first.author_type, first.line, first.review_id, first.outdated) == (
        "coderabbitai[bot]",
        "Bot",
        3,
        9,
        False,
    )
    assert (second.author, second.in_reply_to, second.outdated, second.original_line) == ("", 1, True, 3)
    assert gh.reviews("octo/app", 7)[0].state == "COMMENTED"
    assert gh.issue_comments("octo/app", 7)[0].body == "hi"


def test_post_review_sends_the_commit_and_right_side_line_comments(http_server: ScriptedServer) -> None:
    http_server.route(
        "POST", "/repos/octo/app/pulls/7/reviews", {"id": 11, "state": "COMMENTED", "body": "S", "commit_id": "a" * 40}
    )
    review = make(http_server).post_review(
        "octo/app",
        7,
        commit_id="a" * 40,
        body="S",
        comments=[ReviewLineComment("a.py", 10, "one"), ReviewLineComment("b.py", 20, "two", start_line=18)],
    )
    assert review.id == 11
    sent = http_server.requests[0].json()
    assert sent["commit_id"] == "a" * 40
    assert sent["event"] == "COMMENT"
    assert sent["body"] == "S"
    assert sent["comments"][0] == {"path": "a.py", "line": 10, "side": "RIGHT", "body": "one"}
    assert sent["comments"][1]["start_line"] == 18
    assert sent["comments"][1]["start_side"] == "RIGHT"


def test_a_span_that_does_not_start_before_its_line_is_a_single_line(http_server: ScriptedServer) -> None:
    assert "start_line" not in ReviewLineComment("a", 5, "x", start_line=5).to_json()


def test_errors_raise_http_error_without_the_token(http_server: ScriptedServer) -> None:
    http_server.route("GET", "/repos/octo/app/pulls/404", {"message": "Not Found"}, status=404)
    http_server.route("GET", "/repos/octo/app/pulls/9", "not json")
    gh = make(http_server, token="sekret")
    with pytest.raises(HttpError) as err:
        gh.pull("octo/app", 404)
    assert err.value.status == 404
    assert "sekret" not in str(err.value)
    with pytest.raises(HttpError, match="not JSON"):
        gh.pull("octo/app", 9)


def test_a_list_endpoint_that_answers_an_object_is_an_error(http_server: ScriptedServer) -> None:
    http_server.route("GET", "/repos/octo/app/pulls/7/files", {"message": "oops"})
    with pytest.raises(HttpError, match="expected a JSON list"):
        make(http_server).files("octo/app", 7)


def test_clone_url_follows_the_api_host() -> None:
    assert GitHub("t").clone_url("octo/app") == "https://github.com/octo/app.git"
    assert (
        GitHub("t", api_url="https://ghe.example.invalid/api/v3").clone_url("o/a")
        == "https://ghe.example.invalid/o/a.git"
    )
    assert GitHub("t", api_url="http://127.0.0.1:9").clone_url("o/a") == "http://127.0.0.1:9/o/a.git"


def test_a_token_is_not_sent_over_plain_http_to_a_remote_host() -> None:
    with pytest.raises(ValueError, match="https"):
        GitHub("t", api_url="http://ghe.example.invalid/api/v3")
    GitHub("", api_url="http://ghe.example.invalid/api/v3")  # no token, nothing to leak
    GitHub("t", api_url="http://127.0.0.1:9")  # loopback is for tests and tunnels


def test_fork_detection_ignores_case() -> None:
    same = PullRequest.from_json("OCTO/App", pr_json())
    assert not same.is_fork
