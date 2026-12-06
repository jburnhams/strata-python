"""Check out an exact commit of a repository into a directory, so a program (or an agent) can read the files and run a
build at the commit it was asked about, not at whatever a branch points to a minute later.

    from strata_python.gitrepo import checkout_temp

    with checkout_temp("https://github.com/octo/app.git", head_sha, base_sha, token=token) as co:
        co.base_sha                                  # the merge-base of base and head: where the PR's diff starts
        co.git("diff", "-U5", "-M", "--no-color", co.base_sha, co.head_sha)
        (co.path / "pyproject.toml").read_text()

Why it exists: a pull-request review is bound to a head SHA. Reading files with the API, or from a clone of the branch,
lets the PR move under the reviewer; a checkout verified against the SHA means every file read and every build the
review runs is of the code the findings are about (agent-design `spec/review.md` §8, the snapshot contract).

Rules:
- The commit is fetched by SHA (GitHub allows it) into a fresh repository: no branch names, so a force-push or a
  deleted branch cannot change what is checked out. The result is verified with `git rev-parse HEAD`; a different
  commit raises `CheckoutError`.
- A blobless partial clone (`--filter=blob:none`): every commit and tree is fetched so `merge-base` and
  `diff --name-status` work, and file contents are fetched on demand when the checkout (or a later `git show`)
  needs them. Large repositories are fast to start, and nothing but the head tree is downloaded in full.
- The token is passed to git through `GIT_CONFIG_*` environment variables as an `Authorization` header for https URLs
  only. It is never in the URL, in `.git/config` or in an argument list (so not in `ps`), and `CheckoutError` messages
  have it removed.
- `Checkout.git()` is a read tool: it runs git in the checkout with no prompts or pager, with `core.fsmonitor`, external
  diff drivers and hooks switched off, and with a timeout and output cap. It does not stop a caller running a write
  command, so give it fixed arguments, and never pass it a model's text as a command.
- The checkout is a worktree the caller owns: `remove()` (or leaving `checkout_temp`) deletes it. Nothing is cached
  across calls: two reviews of two SHAs never share files.
"""

from __future__ import annotations

import base64
import contextlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from strata_python import oslib

SHA = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_TIMEOUT_S = 600.0
MAX_OUTPUT_BYTES = 50_000_000
PATCH_COMMANDS = frozenset({"diff", "show", "log"})  # commands that can run external diff drivers and textconv filters


class CheckoutError(RuntimeError):
    """The commit could not be fetched or checked out, or the checkout is not the commit asked for."""


def _env(token: str | None, url: str, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a git run: the caller's own (so its proxy, CA bundle, credential helper and ssh settings keep
    working), with prompts, pager and optional locks off, and the token as a header for https URLs.

    The user's git config is deliberately not disabled: the repository here is one this module just created, so no
    repository-supplied config exists to distrust, and the config that is there is the caller's own and is what lets git
    reach the host (a corporate proxy, an SSH key, a helper that holds the token)."""
    env = dict(os.environ)
    env.update(LC_ALL="C", GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat", GIT_OPTIONAL_LOCKS="0")
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
    ):  # a parent git's repository location must not leak in: it would redirect init, config and fetch
        env.pop(name, None)
    if token and url.startswith("https://"):
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        # Append after the caller's own GIT_CONFIG_* entries (a required proxy, say) rather than replacing them.
        try:
            n = max(int(env.get("GIT_CONFIG_COUNT", "0")), 0)
        except ValueError:
            n = 0
        env.update(
            {
                "GIT_CONFIG_COUNT": str(n + 1),
                f"GIT_CONFIG_KEY_{n}": "http.extraheader",
                f"GIT_CONFIG_VALUE_{n}": f"Authorization: Basic {basic}",
            }
        )
    env.update(extra or {})
    return env


def _drain(stream: IO[bytes], cap: int, sink: bytearray, over: threading.Event) -> None:
    """Read a pipe to its end, keeping at most `cap` + 1 bytes; going past the cap sets `over` (the caller stops git)."""
    while chunk := stream.read(65536):
        if len(sink) <= cap:
            sink += chunk[: cap + 1 - len(sink)]
        if len(sink) > cap:
            over.set()


def _run(
    cwd: Path, args: list[str], env: Mapping[str, str], *, timeout: float, max_bytes: int = 1 << 20
) -> subprocess.CompletedProcess[bytes]:
    """Run git, holding at most `max_bytes` + 1 of its stdout in memory (and as much of stderr): a huge blob is not
    read whole, git is stopped once the cap is passed. The timeout ends git and everything it started, and the wait
    for the pipes is bounded too, since a helper that inherited a pipe can keep it open on Windows."""
    try:
        proc = subprocess.Popen(  # noqa: S603 - arguments the caller controls
            ["git", "--no-pager", *args],  # noqa: S607 - `git` from PATH
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **oslib.detached_kwargs(),
        )
    except FileNotFoundError:
        raise CheckoutError("git is not installed or not on PATH") from None
    if proc.stdout is None or proc.stderr is None:  # pragma: no cover - both were requested above
        raise CheckoutError("git started without its output pipes")
    out, err = bytearray(), bytearray()
    over = threading.Event()
    readers = [
        threading.Thread(target=_drain, args=(proc.stdout, max_bytes, out, over), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, 64 * 1024, err, threading.Event()), daemon=True),
    ]
    for t in readers:
        t.start()
    deadline = time.monotonic() + timeout
    timed_out = False
    while proc.poll() is None:
        if over.is_set():
            break
        if time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(0.01)
    if proc.poll() is None:
        oslib.kill_group(proc)
    for t in readers:
        t.join(5.0)
    if timed_out:
        raise CheckoutError(f"git {args[0]} did not finish in {timeout:.0f} s")
    return subprocess.CompletedProcess(args, proc.returncode, bytes(out), bytes(err))


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


@dataclass
class Checkout:
    """A repository directory with `head_sha` checked out (detached). `base_sha` is the merge-base with the base."""

    path: Path
    url: str
    head_sha: str
    base_sha: str
    token: str | None = None

    def git(self, *args: str, check: bool = True, timeout: float = 120.0, max_bytes: int = MAX_OUTPUT_BYTES) -> str:
        """Run `git <args>` in the checkout and return stdout as text (cut at `max_bytes`, with a visible marker).

        Read commands only: `diff`, `show`, `log`, `ls-files`, `grep`, `blame`. Raises `CheckoutError` on a non-zero exit
        unless `check=False`, in which case stdout is returned whatever the status was."""
        # `core.fsmonitor`, external diff drivers and textconv programs come from a repository's own config or
        # attributes; the PR is untrusted, so refuse to run any of them.
        safe = ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull]
        cmd = list(args)
        if cmd and cmd[0] in PATCH_COMMANDS:
            # After the subcommand, not as `-c diff.external=`: that does not stop a driver a `.gitattributes` names, and an
            # empty program makes `git diff` fail outright.
            cmd[1:1] = ["--no-ext-diff", "--no-textconv"]
        done = _run(self.path, [*safe, *cmd], _env(self.token, self.url), timeout=timeout, max_bytes=max_bytes)
        cut = len(done.stdout) > max_bytes  # git was stopped at the cap, so its exit status says nothing
        if check and done.returncode != 0 and not cut:
            raise CheckoutError(
                _redact(
                    f"git {args[0]} failed ({done.returncode}): {done.stderr.decode(errors='replace').strip()}",
                    (self.token or "",),
                )
            )
        out = done.stdout[:max_bytes].decode("utf-8", errors="replace")
        if len(done.stdout) > max_bytes:
            out += f"\n[output cut at {max_bytes} bytes]\n"
        return out

    def remove(self) -> None:
        remove_tree(self.path)


def remove_tree(path: Path) -> None:
    """Delete a directory that holds a git checkout.

    Git writes its pack files read-only, which Windows will not delete, so `rmtree(ignore_errors=True)` silently
    left the checkout behind there. Permissions are loosened first, never through a symbolic link (a checkout is
    untrusted content).
    """
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            p = os.path.join(root, name)
            if not os.path.islink(
                p
            ):  # `follow_symlinks=False` is not supported by `chmod` on Windows before Python 3.13
                with contextlib.suppress(OSError):
                    os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    shutil.rmtree(path, ignore_errors=True)


def checkout(
    url: str,
    head_sha: str,
    base_sha: str,
    dest: str | os.PathLike[str],
    *,
    token: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> Checkout:
    """Fetch `head_sha` and `base_sha` from `url` into the empty directory `dest`, check out `head_sha`, and return a
    `Checkout` whose `base_sha` is `merge-base(base_sha, head_sha)`.

    `base_sha` is the base branch's commit (the PR's `base.sha`); pass the empty string to skip the merge-base (then
    `Checkout.base_sha` is empty). Raises `CheckoutError` for a malformed SHA, a failed fetch, a head that is not the
    commit asked for, or histories with no common ancestor."""
    for name, sha in (("head_sha", head_sha), ("base_sha", base_sha)):
        if sha and not SHA.match(sha):
            raise CheckoutError(f"{name} must be a full 40-character lower-case SHA, got {sha!r}")
    if not head_sha:
        raise CheckoutError("head_sha is required")
    path = Path(dest)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise CheckoutError(f"{path} is not empty: a checkout needs a fresh directory")
    env = _env(token, url)
    secrets = (token or "",)

    def step(*args: str) -> str:
        done = _run(path, list(args), env, timeout=timeout)
        if done.returncode != 0:
            err = _redact(done.stderr.decode(errors="replace").strip(), secrets)
            raise CheckoutError(f"git {args[0]} failed ({done.returncode}): {err}")
        return done.stdout.decode("utf-8", errors="replace").strip()

    step("init", "--quiet")
    step("remote", "add", "origin", url)
    step("config", "extensions.partialClone", "origin")
    wanted = [head_sha] + ([base_sha] if base_sha and base_sha != head_sha else [])
    step("fetch", "--quiet", "--no-tags", "--filter=blob:none", "origin", *wanted)
    step("checkout", "--quiet", "--detach", head_sha)
    actual = step("rev-parse", "HEAD")
    if actual != head_sha:
        raise CheckoutError(
            f"checked out {actual}, not the requested {head_sha}"
        )  # pragma: no cover - git guarantees it
    merge_base = ""
    if base_sha:
        done = _run(path, ["merge-base", base_sha, head_sha], env, timeout=timeout)
        merge_base = done.stdout.decode().strip()
        if done.returncode != 0 or not merge_base:
            raise CheckoutError(f"{base_sha} and {head_sha} have no common ancestor")
    return Checkout(path=path, url=url, head_sha=head_sha, base_sha=merge_base, token=token)


@contextmanager
def checkout_temp(
    url: str, head_sha: str, base_sha: str, *, token: str | None = None, timeout: float = DEFAULT_TIMEOUT_S
) -> Generator[Checkout]:
    """`checkout()` into a new temporary directory that is deleted when the block ends, even on an error."""
    root = Path(tempfile.mkdtemp(prefix="strata-checkout-"))
    try:
        yield checkout(url, head_sha, base_sha, root / "repo", token=token, timeout=timeout)
    finally:
        remove_tree(root)
