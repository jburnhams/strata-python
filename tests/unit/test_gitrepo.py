"""`gitrepo.checkout` against real git repositories on disk, fetched over the `file://` protocol like a remote."""

import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from strata_python import gitrepo

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "tester",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "tester",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}


def git(cwd: Path, *args: str) -> str:
    import os

    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, env={**os.environ, **GIT_ENV}
    )
    return out.stdout.strip()


@pytest.fixture
def remote(tmp_path: Path) -> dict[str, str]:
    """A repository with `main` (a, b) and a branch `feature` off `a` (c): the merge-base of main and feature is a."""
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "uploadpack.allowFilter", "true")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    (repo / "a.txt").write_text("one\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "a")
    a = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "feature")
    (repo / "c.txt").write_text("three\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "c")
    c = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    (repo / "b.txt").write_text("two\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "b")
    b = git(repo, "rev-parse", "HEAD")
    return {"url": repo.as_uri(), "a": a, "b": b, "c": c}


def test_checkout_is_the_exact_commit_with_merge_base(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["c"], remote["b"], tmp_path / "work")
    assert co.head_sha == remote["c"]
    assert co.base_sha == remote["a"]  # the merge-base, not main's tip
    assert (co.path / "c.txt").read_text() == "three\n"
    assert not (co.path / "b.txt").exists()  # main's later commit is not in the tree
    assert co.git("rev-parse", "HEAD").strip() == remote["c"]
    assert co.git("diff", "--name-only", co.base_sha, co.head_sha).split() == ["c.txt"]


def test_checkout_without_a_base_has_no_merge_base(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")
    assert co.base_sha == ""
    assert (co.path / "a.txt").exists()


def test_checkout_temp_removes_the_directory(remote: dict[str, str]) -> None:
    with gitrepo.checkout_temp(remote["url"], remote["c"], remote["b"]) as co:
        root = co.path
        assert root.exists()
    assert not root.exists()


@pytest.mark.parametrize("head", ["main", "abc", "A" * 40, ""])
def test_a_head_must_be_a_full_lower_case_sha(remote: dict[str, str], tmp_path: Path, head: str) -> None:
    with pytest.raises(gitrepo.CheckoutError):
        gitrepo.checkout(remote["url"], head, "", tmp_path / "work")


def test_an_unknown_commit_is_refused(remote: dict[str, str], tmp_path: Path) -> None:
    with pytest.raises(gitrepo.CheckoutError, match="fetch failed"):
        gitrepo.checkout(remote["url"], "0" * 40, "", tmp_path / "work")


def test_a_directory_with_files_is_refused(remote: dict[str, str], tmp_path: Path) -> None:
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "x").write_text("x")
    with pytest.raises(gitrepo.CheckoutError, match="not empty"):
        gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")


def test_git_refuses_a_failing_command_and_can_be_told_not_to(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")
    with pytest.raises(gitrepo.CheckoutError, match="show failed"):
        co.git("show", "no-such-rev")
    assert co.git("show", "no-such-rev", check=False) == ""


def test_git_output_is_cut_at_the_cap(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")
    out = co.git("log", "--format=%H", max_bytes=10)
    assert out.startswith(remote["a"][:10])
    assert "[output cut at 10 bytes]" in out


def test_the_callers_environment_is_kept_and_a_parents_git_state_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    env = gitrepo._env(None, "https://example.invalid/r.git")
    assert env["HTTPS_PROXY"] == "http://proxy.invalid:3128"
    assert "GIT_DIR" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"


def test_token_goes_in_the_environment_for_https_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)  # a sandbox may set its own entries; those are kept
    https = gitrepo._env("s3cret", "https://example.invalid/r.git")
    assert "s3cret" not in https["GIT_CONFIG_VALUE_0"]
    assert https["GIT_CONFIG_KEY_0"] == "http.extraheader"
    assert "GIT_CONFIG_COUNT" not in gitrepo._env("s3cret", "file:///x")


def test_errors_never_carry_the_token(tmp_path: Path) -> None:
    assert gitrepo._redact("failed for s3cret here", ("s3cret",)) == "failed for *** here"
    with pytest.raises(gitrepo.CheckoutError) as err:
        gitrepo.checkout("file:///no/such/repo", "1" * 40, "", tmp_path / "work", token="s3cret")
    assert "s3cret" not in str(err.value)


def test_remove_deletes_the_checkout(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")
    co.remove()
    assert not co.path.exists()


def test_histories_with_no_common_ancestor_are_refused(remote: dict[str, str], tmp_path: Path) -> None:
    repo = Path(url2pathname(urlparse(remote["url"]).path))
    git(repo, "checkout", "-q", "--orphan", "unrelated")
    (repo / "z.txt").write_text("z\n")
    git(repo, "add", "z.txt")
    git(repo, "commit", "-q", "-m", "z")
    z = git(repo, "rev-parse", "HEAD")
    with pytest.raises(gitrepo.CheckoutError, match="no common ancestor"):
        gitrepo.checkout(remote["url"], remote["c"], z, tmp_path / "work")


def test_a_git_that_runs_too_long_is_stopped(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")
    # A git that is still running at the deadline: an alias that sleeps. `git log` with a zero timeout was a race, since
    # git could exit before the first poll and so never reach the deadline (it failed on a fast runner).
    sleeper = f'!"{Path(sys.executable).as_posix()}" -c "import time; time.sleep(60)"'
    started = time.monotonic()
    with pytest.raises(gitrepo.CheckoutError, match="did not finish"):
        co.git("-c", f"alias.sleeper={sleeper}", "sleeper", timeout=0.5)
    assert time.monotonic() - started < 30  # the sleeper was stopped, not waited for


def test_a_missing_git_is_explained(remote: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(gitrepo.CheckoutError, match="not installed"):
        gitrepo.checkout(remote["url"], remote["a"], "", tmp_path / "work")


def test_caller_git_config_entries_are_kept_and_the_token_header_is_appended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "http.proxy")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "http://proxy.invalid:3128")
    env = gitrepo._env("s3cret", "https://example.invalid/r.git")
    assert env["GIT_CONFIG_COUNT"] == "2"
    assert env["GIT_CONFIG_KEY_0"] == "http.proxy"
    assert env["GIT_CONFIG_KEY_1"] == "http.extraheader"


def test_repository_location_variables_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_DIR"):
        monkeypatch.setenv(name, "/elsewhere")
    env = gitrepo._env(None, "file:///x")
    assert not {"GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_DIR"} & set(env)


def test_output_is_capped_while_it_is_read(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["c"], "", tmp_path / "work")
    out = co.git("log", "-p", max_bytes=10)
    assert out.startswith("commit ")
    assert "[output cut at 10 bytes]" in out


def test_a_named_diff_driver_and_textconv_are_not_run(remote: dict[str, str], tmp_path: Path) -> None:
    co = gitrepo.checkout(remote["url"], remote["c"], "", tmp_path / "work")
    marker = tmp_path / "ran"
    (co.path / ".gitattributes").write_text("*.txt diff=evil\n")
    git(co.path, "config", "diff.evil.command", f"python3 -c \"open(r'{marker}','w').write('x')\"")
    git(co.path, "config", "diff.evil.textconv", f"python3 -c \"open(r'{marker}','w').write('x')\"")
    co.git("diff", remote["a"], remote["c"])
    assert not marker.exists()
