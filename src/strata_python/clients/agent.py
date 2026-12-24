"""Client for strata-agent, which runs a model with tools until the work is done: standard library only.

    from strata_python.clients import agent

    run = agent.submit("Read this term ...", system_prompt=RULES, model="acp-medium",
                       mcp_servers=["http://127.0.0.1:8378/mcp"], subject="terms/agent")
    run = agent.wait(run.id, timeout=600)        # until it ends
    run.ok, run.summary                          # what the run said when it finished
    answer = agent.json_answer(run)              # the same, when it was asked to answer in JSON

A run given `mcp_servers` can call those servers' tools (see `strata_python.mcp` for offering an app's own), and ends by
calling `Complete` with a status and a summary; without them it answers in text. The strata-agent worker does the work,
so a run stays `queued` while no worker is running. It has no wait-for-change request, so `wait` asks every few seconds.

The service URL is `STRATA_AGENT_URL` (default `http://127.0.0.1:8360`), read on each call. Errors are `Rejected` (4xx)
and `Unavailable` (down or 5xx), re-exported from `strata_python.client`. A submit is never sent twice, so an
`Unavailable` from it may still have queued the run: give runs a `subject` and look before asking again. `Run.raw` keeps
the whole answer, so fields a newer server adds can be read before this client knows them."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from strata_python.client import Json, Rejected, ServiceClient, Unavailable, env_url

DEFAULT_URL = "http://127.0.0.1:8360"
ENV_URL = env_url("STRATA_AGENT_URL", DEFAULT_URL)
FINISHED = frozenset({"done", "failed", "blocked", "budget_exhausted"})

__all__ = [
    "DEFAULT_URL",
    "ENV_URL",
    "FINISHED",
    "AgentClient",
    "Rejected",
    "Run",
    "Unavailable",
    "available",
    "json_answer",
    "run",
    "submit",
    "transcript",
    "wait",
]


def _empty_json() -> Json:
    return {}


@dataclass(frozen=True)
class Run:
    """One run as strata-agent reports it. `summary` is its closing words, or why it stopped."""

    id: int
    status: str
    model: str
    turns: int = 0
    cost_usd: float = 0.0
    summary: str = ""
    raw: Json = field(default_factory=_empty_json, repr=False)

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    @property
    def ok(self) -> bool:
        return self.status == "done"

    @classmethod
    def from_json(cls, d: Json) -> Run:
        outcome = cast("Json", d.get("outcome") or {})
        return cls(
            id=int(d["id"]),
            status=str(d["status"]),
            # The model that answered, once known: a group such as `acp-medium` is only what was asked for.
            model=str(d.get("resolved_model") or d.get("model") or ""),
            turns=int(d.get("turns") or 0),
            cost_usd=float(d.get("cost_usd") or 0),
            summary=str(outcome.get("summary") or outcome.get("text") or outcome.get("error") or ""),
            raw=d,
        )


def json_answer(run: Run) -> Json:
    """The JSON object in a finished run's summary. Models wrap one in a code fence or a sentence, so the first object
    found is taken; ValueError (with the run's id) when there is none or the run did not finish."""
    if not run.ok:
        raise ValueError(f"Run {run.id} ended {run.status}: {run.summary or 'no reason given'}")
    decoder = json.JSONDecoder()
    at = run.summary.find("{")
    while at >= 0:
        try:
            return cast("Json", decoder.raw_decode(run.summary, at)[0])
        except json.JSONDecodeError:
            at = run.summary.find("{", at + 1)
    raise ValueError(f"Run {run.id} did not answer with a JSON object: {run.summary[:200]!r}")


class AgentClient:
    """Typed client around `ServiceClient` for strata-agent's `/api/runs`."""

    def __init__(
        self,
        base_url: str | Callable[[], str] = ENV_URL,
        *,
        app: str | None = None,
        timeout: float = 30,
        retries: int = 2,
        backoff_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = ServiceClient(
            base_url, app=app, timeout=timeout, retries=retries, backoff_s=backoff_s, sleep=sleep
        )
        self._sleep = sleep

    def url(self) -> str:
        return self._http.url()

    def available(self, timeout: float = 2.0) -> bool:
        return self._http.available(timeout=timeout)

    def submit(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        template: str | None = None,
        model: str | None = None,
        priority: str | None = None,
        max_turns: int | None = None,
        max_cost_usd: float | None = None,
        criteria: Sequence[str] | None = None,
        mcp_servers: Sequence[str] = (),
        subject: str | None = None,
    ) -> Run:
        """Queue a run and return it at once. What is left out is the template's, else strata-agent's default."""
        body: Json = {
            "initial_user_message": prompt,
            "system_prompt": system_prompt,
            "template_name": template,
            "model": model,
            "priority": priority,
            "max_turns": max_turns,
            "max_cost_usd": max_cost_usd,
            "criteria": None if criteria is None else list(criteria),
            "mcp_servers": list(mcp_servers) or None,
            "subject": subject,
        }
        # Only what was asked for: an older strata-agent is then never sent a field it does not have by accident.
        sent = {k: v for k, v in body.items() if v is not None}
        return Run.from_json(cast("Json", self._http.post("/api/runs", sent)))

    def run(self, run_id: int) -> Run:
        return Run.from_json(cast("Json", self._http.get(f"/api/runs/{run_id}")))

    def transcript(self, run_id: int) -> str:
        """Every turn as one Markdown text: requests, answers, tool calls and results."""
        data, _ = self._http.get_bytes(f"/api/runs/{run_id}/transcript", accept="text/markdown")
        return data.decode()

    def wait(
        self,
        run_id: int,
        *,
        timeout: float | None = None,
        poll_s: float = 5,
        clock: Callable[[], float] = time.monotonic,
    ) -> Run:
        """Ask until the run ends; TimeoutError after `timeout` seconds (the run itself carries on)."""
        end = None if timeout is None else clock() + timeout
        while True:
            found = self.run(run_id)
            if found.finished:
                return found
            left = poll_s if end is None else end - clock()
            if left <= 0:
                raise TimeoutError(f"Run {run_id} did not finish in {timeout} s (last: {found.status})")
            self._sleep(min(poll_s, left))


def available(*, timeout: float = 2.0, app: str | None = None) -> bool:
    return AgentClient(app=app).available(timeout=timeout)


def submit(prompt: str, *, app: str | None = None, **options: Any) -> Run:
    """`AgentClient.submit` on the configured service; the options are that method's."""
    return AgentClient(app=app).submit(prompt, **options)


def run(run_id: int, *, app: str | None = None) -> Run:
    return AgentClient(app=app).run(run_id)


def transcript(run_id: int, *, app: str | None = None) -> str:
    return AgentClient(app=app).transcript(run_id)


def wait(run_id: int, *, timeout: float | None = None, poll_s: float = 5, app: str | None = None) -> Run:
    return AgentClient(app=app).wait(run_id, timeout=timeout, poll_s=poll_s)
