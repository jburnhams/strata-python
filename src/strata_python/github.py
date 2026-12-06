"""A typed client for the parts of the GitHub REST API an app that reads and reviews pull requests needs: list and read
pull requests, their changed files, review comments, reviews and conversation comments, and post one review with
line comments.

    from strata_python.github import GitHub

    from strata_python.github import GitHub, ReviewLineComment

    gh = GitHub()                                   # token from GITHUB_TOKEN (or GH_TOKEN), never put in a URL
    for pr in gh.pulls("octo/app", state="open"):
        if not pr.draft and pr.author_type != "Bot":
            comments = gh.review_comments("octo/app", pr.number)
    pr = gh.pull("octo/app", 7)                     # the head SHA is read from the PR the review is posted on
    gh.post_review("octo/app", 7, commit_id=pr.head_sha, body="Two findings.", comments=[
        ReviewLineComment(path="src/a.py", line=12, body="`x` can be None here.")])

Why it is here and not in one app: strata-agent reviews pull requests, and the same reads (which PR heads exist, what a
human or a bot already said) are what a back-test of the review needs, what a release script needs and what any app
that comments on a PR needs. Built on `strata_python.http.Http`, so it gets the polite pacing, Retry-After and
retry rules for free. Standard library only.

Rules:
- The token is sent as `Authorization: Bearer`, only to the API host this client was made for, and is never logged,
  put in a URL or included in an error message. Without one, public repositories still read (60 requests an hour).
- Every list is read with `per_page=100` and `page=N` until a short page: `--paginate`-style link following stops
  silently on some proxies, and a counted loop does not. `max_items` bounds a runaway list.
- Fields the module does not name stay in `.raw`, so a field GitHub adds is there before this module learns its name.
- A review is posted with `commit_id` (the head SHA that was read) so GitHub anchors every comment to the code that
  was reviewed, even if the author pushes while the review is being written. A comment's `line` is the line in the
  NEW file at that commit (`side="RIGHT"`), which is the convention of agent-design's review envelope.
- Nothing here deletes or merges. Posting is the only write, and it is an explicit call.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from strata_python.http import Http, HttpError, Reply

Json = dict[str, Any]
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
DEFAULT_API_URL = "https://api.github.com"
PAGE_SIZE = 100
ReviewEvent = Literal["COMMENT", "APPROVE", "REQUEST_CHANGES"]


def _s(data: Mapping[str, Any], key: str, default: str = "") -> str:
    value = data.get(key)
    return value if isinstance(value, str) else default


def _i(data: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = data.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _d(data: Mapping[str, Any], key: str) -> Json:
    value = data.get(key)
    return cast(Json, value) if isinstance(value, dict) else {}


def _login(data: Mapping[str, Any], key: str) -> tuple[str, str]:
    """`(login, type)` of the user object under `key`; empty strings when GitHub sends none (a deleted account)."""
    user = _d(data, key)
    return _s(user, "login"), _s(user, "type")


@dataclass
class PullRequest:
    """One pull request, with the SHAs a review is bound to. `base_sha` is the base branch tip when the PR was last
    updated; the diff a reviewer reads starts at the merge-base of that and `head_sha` (`gitrepo.Checkout.base_sha`)."""

    repo: str
    number: int
    title: str
    body: str
    state: str
    draft: bool
    merged: bool
    author: str
    author_type: str
    head_sha: str
    head_ref: str
    head_repo: str
    base_sha: str
    base_ref: str
    url: str
    updated_at: str
    additions: int = 0
    deletions: int = 0
    changed_files: int = 0
    raw: Json = field(default_factory=lambda: {})

    @property
    def ref(self) -> str:
        """`owner/name#number`, the form a pipeline parameter and a log line use."""
        return f"{self.repo}#{self.number}"

    @property
    def is_fork(self) -> bool:
        return bool(self.head_repo) and self.head_repo.lower() != self.repo.lower()  # GitHub names are case-insensitive

    @classmethod
    def from_json(cls, repo: str, data: Mapping[str, Any]) -> PullRequest:
        head, base = _d(data, "head"), _d(data, "base")
        author, author_type = _login(data, "user")
        return cls(
            repo=repo,
            number=_i(data, "number"),
            title=_s(data, "title"),
            body=_s(data, "body"),
            state=_s(data, "state"),
            draft=bool(data.get("draft")),
            merged=bool(data.get("merged") or data.get("merged_at")),
            author=author,
            author_type=author_type,
            head_sha=_s(head, "sha"),
            head_ref=_s(head, "ref"),
            head_repo=_s(_d(head, "repo"), "full_name"),
            base_sha=_s(base, "sha"),
            base_ref=_s(base, "ref"),
            url=_s(data, "html_url"),
            updated_at=_s(data, "updated_at"),
            additions=_i(data, "additions"),
            deletions=_i(data, "deletions"),
            changed_files=_i(data, "changed_files"),
            raw=dict(data),
        )


@dataclass
class ChangedFile:
    """A file of the PR as GitHub lists it. `patch` is None for a binary or a very large file."""

    path: str
    status: str
    additions: int
    deletions: int
    previous_path: str | None
    patch: str | None
    raw: Json = field(default_factory=lambda: {})

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ChangedFile:
        patch = data.get("patch")
        previous = _s(data, "previous_filename")
        return cls(
            path=_s(data, "filename"),
            status=_s(data, "status"),
            additions=_i(data, "additions"),
            deletions=_i(data, "deletions"),
            previous_path=previous or None,
            patch=patch if isinstance(patch, str) else None,
            raw=dict(data),
        )


@dataclass
class ReviewComment:
    """A comment on a line of the diff. `line` is the line in the new file at `commit_id`, or None when the comment
    is outdated (the line moved or went); `original_line` is where it was made, on `original_commit_id`."""

    id: int
    review_id: int | None
    in_reply_to: int | None
    author: str
    author_type: str
    path: str
    line: int | None
    original_line: int | None
    side: str
    commit_id: str
    original_commit_id: str
    body: str
    created_at: str
    raw: Json = field(default_factory=lambda: {})

    @property
    def outdated(self) -> bool:
        return self.line is None

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ReviewComment:
        author, author_type = _login(data, "user")
        review_id, reply_to = data.get("pull_request_review_id"), data.get("in_reply_to_id")
        line, original = data.get("line"), data.get("original_line")
        return cls(
            id=_i(data, "id"),
            review_id=review_id if isinstance(review_id, int) else None,
            in_reply_to=reply_to if isinstance(reply_to, int) else None,
            author=author,
            author_type=author_type,
            path=_s(data, "path"),
            line=line if isinstance(line, int) else None,
            original_line=original if isinstance(original, int) else None,
            side=_s(data, "side", "RIGHT"),
            commit_id=_s(data, "commit_id"),
            original_commit_id=_s(data, "original_commit_id"),
            body=_s(data, "body"),
            created_at=_s(data, "created_at"),
            raw=dict(data),
        )


@dataclass
class Review:
    """A submitted review: its verdict, its summary text and the commit it was made on."""

    id: int
    author: str
    author_type: str
    state: str
    body: str
    commit_id: str
    submitted_at: str
    raw: Json = field(default_factory=lambda: {})

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Review:
        author, author_type = _login(data, "user")
        return cls(
            id=_i(data, "id"),
            author=author,
            author_type=author_type,
            state=_s(data, "state"),
            body=_s(data, "body"),
            commit_id=_s(data, "commit_id"),
            submitted_at=_s(data, "submitted_at"),
            raw=dict(data),
        )


@dataclass
class IssueComment:
    """A comment in the PR's conversation (not on a line)."""

    id: int
    author: str
    author_type: str
    body: str
    created_at: str
    raw: Json = field(default_factory=lambda: {})

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> IssueComment:
        author, author_type = _login(data, "user")
        return cls(
            id=_i(data, "id"),
            author=author,
            author_type=author_type,
            body=_s(data, "body"),
            created_at=_s(data, "created_at"),
            raw=dict(data),
        )


@dataclass
class ReviewLineComment:
    """A comment to post on a line of the new file. `start_line` makes it span `start_line..line`."""

    path: str
    line: int
    body: str
    start_line: int | None = None

    def to_json(self) -> Json:
        out: Json = {"path": self.path, "line": self.line, "side": "RIGHT", "body": self.body}
        if self.start_line is not None and self.start_line < self.line:
            out.update(start_line=self.start_line, start_side="RIGHT")
        return out


class GitHub:
    """Reads and the one write (a review) against one GitHub API host."""

    def __init__(
        self,
        token: str | None = None,
        *,
        api_url: str = DEFAULT_API_URL,
        user_agent: str = "strata-python-github",
        http: Http | None = None,
    ) -> None:
        self.token = (
            token if token is not None else (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "")
        )
        self.api_url = api_url.rstrip("/")
        parts = urlsplit(self.api_url)
        if self.token and parts.scheme != "https" and parts.hostname not in LOOPBACK_HOSTS:
            # A bearer token over plain http would cross the network readable; loopback is for tests and tunnels.
            raise ValueError(f"refusing to send a GitHub token to {self.api_url}: use an https:// API URL")
        # A short gap between requests: GitHub's secondary limits punish bursts more than steady use.
        self.http = http or Http(user_agent, min_interval=0.1)

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _get_json(self, path: str, params: Mapping[str, object] | None = None) -> Any:
        reply = self.http.get(self.api_url + path, params=params, headers=self._headers()).raise_for_status()
        try:
            return reply.json()
        except ValueError:
            raise HttpError(
                Reply(reply.url, reply.status, reply.body, reply.headers, error="the body is not JSON")
            ) from None

    def _pages(self, path: str, params: Mapping[str, object] | None = None, *, max_items: int = 1000) -> Iterable[Json]:
        page, seen = 1, 0
        while seen < max_items:
            data = self._get_json(path, {**(params or {}), "per_page": PAGE_SIZE, "page": page})
            if not isinstance(data, list):
                raise HttpError(Reply(self.api_url + path, 200, error="expected a JSON list"))
            items = [cast(Json, x) for x in cast(list[Any], data) if isinstance(x, dict)]
            for item in items:
                seen += 1
                yield item
                if seen >= max_items:
                    return
            if len(cast(list[Any], data)) < PAGE_SIZE:
                return
            page += 1

    def clone_url(self, repo: str) -> str:
        """The https clone URL on the same host as this API (`github.com`, or a GitHub Enterprise host)."""
        host = self.api_url.removeprefix("https://").removeprefix("http://")
        scheme = "http" if self.api_url.startswith("http://") else "https"
        host = "github.com" if host == "api.github.com" else host.removesuffix("/api/v3")
        return f"{scheme}://{host}/{repo}.git"

    # ---- reads -----------------------------------------------------------------------------------------------------

    def pull(self, repo: str, number: int) -> PullRequest:
        return PullRequest.from_json(repo, self._get_json(f"/repos/{repo}/pulls/{number}"))

    def pulls(
        self, repo: str, *, state: Literal["open", "closed", "all"] = "open", max_items: int = 300
    ) -> list[PullRequest]:
        """Pull requests newest-updated first. The list answer carries no `additions` or `changed_files`: `pull()` does."""
        params = {"state": state, "sort": "updated", "direction": "desc"}
        return [
            PullRequest.from_json(repo, d) for d in self._pages(f"/repos/{repo}/pulls", params, max_items=max_items)
        ]

    def files(self, repo: str, number: int) -> list[ChangedFile]:
        return [ChangedFile.from_json(d) for d in self._pages(f"/repos/{repo}/pulls/{number}/files", max_items=3000)]

    def review_comments(self, repo: str, number: int) -> list[ReviewComment]:
        return [ReviewComment.from_json(d) for d in self._pages(f"/repos/{repo}/pulls/{number}/comments")]

    def reviews(self, repo: str, number: int) -> list[Review]:
        return [Review.from_json(d) for d in self._pages(f"/repos/{repo}/pulls/{number}/reviews")]

    def issue_comments(self, repo: str, number: int) -> list[IssueComment]:
        return [IssueComment.from_json(d) for d in self._pages(f"/repos/{repo}/issues/{number}/comments")]

    # ---- the write -------------------------------------------------------------------------------------------------

    def post_review(
        self,
        repo: str,
        number: int,
        *,
        commit_id: str,
        body: str,
        comments: Iterable[ReviewLineComment] = (),
        event: ReviewEvent = "COMMENT",
    ) -> Review:
        """Submit one review on `commit_id`. The default `COMMENT` event never approves or blocks a merge."""
        payload: Json = {
            "commit_id": commit_id,
            "body": body,
            "event": event,
            "comments": [c.to_json() for c in comments],
        }
        reply = self.http.post(
            f"{self.api_url}/repos/{repo}/pulls/{number}/reviews", json_body=payload, headers=self._headers()
        ).raise_for_status()
        return Review.from_json(cast(Json, reply.json()))
