import asyncio
import contextlib
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI

from strata_python.live import live_server


def test_live_server_stops_after_the_block():
    import urllib.error
    import urllib.request

    app = FastAPI()
    with live_server(app) as base:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/nothing")
        assert e.value.code == 404
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(base + "/nothing")


def test_live_server_reports_a_server_that_is_not_up_in_time():
    # a start-up slower than the timeout: with an instant one and timeout=0, a fast runner sometimes had the server up
    # before the first check (ubuntu CI, 2026-11-28), and nothing was raised
    @contextlib.asynccontextmanager
    async def slow(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.sleep(2)
        yield

    with pytest.raises(RuntimeError, match="did not start"), live_server(FastAPI(lifespan=slow), timeout=0.2):
        pass
