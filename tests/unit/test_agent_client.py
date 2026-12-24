"""strata_python.clients.agent against a real FastAPI stand-in on loopback (`live_app`)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse

from strata_python.clients import agent
from strata_python.testing import Sleeper


@pytest.fixture
def service():
    """Runs that end on their third read, as a worker elsewhere would finish them."""
    app = FastAPI()
    bodies: list[dict[str, object]] = []
    reads = {"n": 0}

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.post("/api/runs")
    async def create(request: Request):
        body = await request.json()
        if not body["initial_user_message"].strip():
            raise HTTPException(400, "Enter a task prompt for the run.")
        bodies.append({**body, "app": request.headers.get("x-strata-app")})
        return {"id": 7, "status": "queued", "model": body.get("model", "default"), "outcome": None}

    @app.get("/api/runs/{run_id}")
    def read(run_id: int):
        if run_id != 7:
            raise HTTPException(404, f"There is no run {run_id}.")
        reads["n"] += 1
        row = {"id": 7, "status": "running", "model": "acp-medium", "resolved_model": None, "turns": 1, "outcome": None}
        if reads["n"] >= 3:
            row |= {"status": "done", "resolved_model": "agy/x", "turns": 4, "cost_usd": 0.25, "newer_field": 1}
            row["outcome"] = {"status": "done", "summary": 'Here it is:\n```json\n{"outcome": "adopt"}\n```'}
        return row

    @app.get("/api/runs/{run_id}/transcript", response_class=PlainTextResponse)
    def transcript(run_id: int):
        return f"# Run {run_id}\n"

    return app, bodies


def test_a_run_is_queued_waited_for_and_read(service, live_app, monkeypatch):
    app, bodies = service
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_AGENT_URL", base)
        assert agent.available()
        queued = agent.submit(
            "Read this",
            app="myapp",
            model="acp-medium",
            criteria=["read"],
            mcp_servers=["http://127.0.0.1:1/mcp"],
            subject="terms/agent",
        )
        assert (queued.id, queued.finished, queued.model) == (7, False, "acp-medium")
        # What was not asked for is not sent, so the template's or strata-agent's own default holds.
        assert bodies == [
            {
                "initial_user_message": "Read this",
                "model": "acp-medium",
                "criteria": ["read"],
                "mcp_servers": ["http://127.0.0.1:1/mcp"],
                "subject": "terms/agent",
                "app": "myapp",
            }
        ]
        assert agent.run(7).status == "running"
        done = agent.wait(7, poll_s=0.01, timeout=20)
        assert done.ok
        assert done.finished
        assert (done.model, done.turns, done.cost_usd) == ("agy/x", 4, 0.25)
        assert done.raw["newer_field"] == 1
        assert agent.json_answer(done) == {"outcome": "adopt"}
        assert agent.transcript(7) == "# Run 7\n"


def test_waiting_gives_up_at_the_timeout_and_refusals_say_why(service, live_app):
    app, _ = service
    now = iter([0.0, 1.0, 11.0])
    sleep = Sleeper()
    with live_app(app) as base:
        client = agent.AgentClient(base, sleep=sleep)
        assert client.url() == base
        with pytest.raises(TimeoutError, match=r"Run 7 did not finish in 10 s \(last: running\)"):
            client.wait(7, timeout=10, clock=lambda: next(now))
        assert sleep.delays == [5]
        with pytest.raises(agent.Rejected, match="Enter a task prompt"):
            client.submit("  ")
        with pytest.raises(agent.Rejected, match="no run 8"):
            client.run(8)


def test_waiting_without_a_timeout_carries_on_until_the_run_ends(service, live_app):
    app, _ = service
    sleep = Sleeper()
    with live_app(app) as base:
        assert agent.AgentClient(base, sleep=sleep).wait(7, poll_s=3).ok
    assert sleep.delays == [3, 3]


def finished(summary: str, status: str = "done") -> agent.Run:
    return agent.Run(id=3, status=status, model="m", summary=summary)


def test_json_answer_skips_braces_that_are_not_json_and_names_the_run_it_could_not_read():
    assert agent.json_answer(finished('The set {a, b} gives {"n": {"deep": 1}} at last')) == {"n": {"deep": 1}}
    with pytest.raises(ValueError, match="Run 3 did not answer with a JSON object: 'no braces'"):
        agent.json_answer(finished("no braces"))
    with pytest.raises(ValueError, match="Run 3 ended failed: no reason given"):
        agent.json_answer(finished("", "failed"))


def test_a_failed_runs_summary_is_its_error():
    row = {"id": 1, "status": "failed", "model": "m", "outcome": {"error": "MCP discovery failed"}}
    assert agent.Run.from_json(row).summary == "MCP discovery failed"


def test_local_default_url_matches_the_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STRATA_AGENT_URL", raising=False)
    assert agent.AgentClient().url() == agent.DEFAULT_URL == "http://127.0.0.1:8360"
