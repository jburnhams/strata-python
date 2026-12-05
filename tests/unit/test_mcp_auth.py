"""OAuth sign-in for McpHttpClient, against a real local HTTP server that plays the resource and the authorization server.

No mocks: discovery, the authorization redirect, PKCE, the token request and the bearer on each MCP request all go over
real sockets. The server checks what the spec asks of a client (S256 challenge, RFC 8707 resource, the verifier that
matches the challenge), so a client that skips any of them fails here.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from strata_python import mcp, mcp_auth


@dataclass
class FakeAuthServer:
    """A resource server (`/mcp`, `/.well-known/...`) and an authorization server on one port."""

    base: str = ""
    expires_in: int = 3600
    issue_refresh: bool = True
    iss_in_redirect: bool = True
    codes: dict[str, dict[str, str]] = field(default_factory=dict)
    access_tokens: set[str] = field(default_factory=set)
    refresh_tokens: dict[str, str] = field(default_factory=dict)
    token_requests: list[dict[str, str]] = field(default_factory=list)
    registrations: list[dict[str, Any]] = field(default_factory=list)
    authorize_requests: list[dict[str, str]] = field(default_factory=list)
    mcp_calls: list[str] = field(default_factory=list)
    _counter: int = 0

    def _new(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter}"


def _make_handler(server: FakeAuthServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _json(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _body_form(self) -> dict[str, str]:
            length = int(self.headers.get("Content-Length") or 0)
            return {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8")).items()}

        def do_GET(self) -> None:
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)
            if url.path == "/.well-known/oauth-protected-resource/mcp":
                self._json(
                    200,
                    {
                        "resource": f"{server.base}/mcp",
                        "authorization_servers": [server.base],
                        "scopes_supported": ["mcp:tools"],
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server":
                self._json(
                    200,
                    {
                        "issuer": server.base,
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "registration_endpoint": f"{server.base}/register",
                        "client_id_metadata_document_supported": True,
                        "code_challenge_methods_supported": ["S256"],
                        "authorization_response_iss_parameter_supported": True,
                    },
                )
            elif url.path == "/authorize":
                params = {k: v[0] for k, v in query.items()}
                server.authorize_requests.append(params)
                code = server._new("code")
                server.codes[code] = {
                    "challenge": params.get("code_challenge", ""),
                    "resource": params.get("resource", ""),
                }
                location = f"{params['redirect_uri']}?code={code}&state={params['state']}"
                if server.iss_in_redirect:
                    location += f"&iss={urllib.parse.quote(server.base, safe='')}"
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path == "/.well-known/oauth-protected-resource/nopkce/mcp":
                self._json(
                    200, {"resource": f"{server.base}/nopkce/mcp", "authorization_servers": [f"{server.base}/nopkce"]}
                )
            elif url.path == "/.well-known/oauth-authorization-server/nopkce":
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/nopkce",
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/text":
                data = b"not json at all"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/.well-known/oauth-protected-resource/mismatch/mcp":
                self._json(200, {"resource": f"{server.base}/other", "authorization_servers": [server.base]})
            elif url.path == "/.well-known/oauth-authorization-server/wrongiss":
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/evil",
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/noissuer":
                self._json(
                    200,
                    {
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/slash":
                # RFC 8414 section 3.3 compares the issuer exactly: a trailing slash is a different issuer.
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/slash/",
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/plainhttp":
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/plainhttp",
                        "authorization_endpoint": "http://auth.example.com/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            elif url.path == "/redirect-away":
                self.send_response(302)
                self.send_header("Location", "http://example.com/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path == "/.well-known/oauth-protected-resource/no-servers/mcp":
                self._json(200, {"resource": f"{server.base}/no-servers/mcp"})
            elif url.path == "/.well-known/openid-configuration/tenant1":
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/tenant1",
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/no-token-endpoint":
                self._json(200, {"issuer": server.base, "authorization_endpoint": f"{server.base}/authorize"})
            elif url.path.removeprefix("/.well-known/oauth-authorization-server/") in _SECRET_SERVERS:
                name = url.path.removeprefix("/.well-known/oauth-authorization-server/")
                methods, token_path = _SECRET_SERVERS[name]
                self._json(
                    200,
                    {
                        "issuer": f"{server.base}/{name}",
                        "authorization_endpoint": f"{server.base}/authorize",
                        "token_endpoint": f"{server.base}{token_path}",
                        "code_challenge_methods_supported": ["S256"],
                        "token_endpoint_auth_methods_supported": methods,
                    },
                )
            elif url.path == "/.well-known/oauth-authorization-server/list":
                self._json(200, [])  # type: ignore[arg-type]
            elif url.path == "/.well-known/oauth-authorization-server/fails":
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path == "/mcp":
                auth = self.headers.get("Authorization", "")
                if auth.removeprefix("Bearer ") not in server.access_tokens:
                    self._json(
                        401,
                        {"error": "unauthorized"},
                        {
                            "WWW-Authenticate": f'Bearer resource_metadata="{server.base}/.well-known/oauth-protected-resource/mcp"'
                        },
                    )
                    return
                self._json(200, {"jsonrpc": "2.0", "id": 0, "result": {}})
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/token-empty":
                self._json(200, {"token_type": "Bearer"})
            elif path == "/token-list":
                self._json(200, [])  # type: ignore[arg-type]
            elif path == "/token-refused":
                self._json(400, {"error": "invalid_request"})
            elif path == "/register":
                length = int(self.headers.get("Content-Length") or 0)
                request: dict[str, Any] = json.loads(self.rfile.read(length) or b"{}")
                server.registrations.append(request)
                # Some servers return a secret even to a public registration. The client must not use it.
                self._json(201, {"client_id": server._new("dcr"), "client_secret": "ignored-secret"})
            elif path in ("/token", "/token-secret", "/token-post"):
                form = self._body_form()
                # The two secret endpoints each insist on one way of presenting the pre-registered secret.
                if path == "/token-secret" and self.headers.get("Authorization") != _BASIC_PRE_REGISTERED:
                    self._json(401, {"error": "invalid_client"})
                    return
                if path == "/token-post" and form.get("client_secret") != _PRE_REGISTERED_SECRET:
                    self._json(401, {"error": "invalid_client"})
                    return
                server.token_requests.append(form)
                if form.get("grant_type") == "client_credentials":
                    pass  # no user involved: a token, and no refresh token
                elif form.get("grant_type") == "authorization_code":
                    grant = server.codes.get(form.get("code", ""))
                    if grant is None:
                        self._json(400, {"error": "invalid_grant"})
                        return
                    digest = hashlib.sha256(form.get("code_verifier", "").encode("ascii")).digest()
                    if base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") != grant["challenge"]:
                        self._json(400, {"error": "invalid_grant", "error_description": "PKCE verifier mismatch"})
                        return
                    if form.get("resource") != f"{server.base}/mcp":
                        self._json(400, {"error": "invalid_target", "error_description": "resource mismatch"})
                        return
                elif form.get("grant_type") == "refresh_token":
                    if form.get("refresh_token") == "broken":
                        self._json(400, {"error": "invalid_client"})
                        return
                    if form.get("refresh_token") not in server.refresh_tokens:
                        self._json(400, {"error": "invalid_grant"})
                        return
                    # Rotation, as OAuth servers do it: the refresh token is single-use. The pause widens the window in
                    # which two clients holding the same token would both try to spend it.
                    del server.refresh_tokens[form["refresh_token"]]
                    time.sleep(0.05)
                else:
                    self._json(400, {"error": "unsupported_grant_type"})
                    return
                access = server._new("access")
                server.access_tokens.add(access)
                body: dict[str, Any] = {"access_token": access, "token_type": "Bearer", "expires_in": server.expires_in}
                if server.issue_refresh:
                    refresh = server._new("refresh")
                    server.refresh_tokens[refresh] = access
                    body["refresh_token"] = refresh
                self._json(200, body)
            elif path == "/mcp":
                length = int(self.headers.get("Content-Length") or 0)
                msg = json.loads(self.rfile.read(length).decode("utf-8"))
                method = str(msg.get("method"))
                server.mcp_calls.append(method)
                if self.headers.get("Authorization", "").removeprefix("Bearer ") not in server.access_tokens:
                    self._json(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
                    return
                if method == "initialize":
                    self._json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": msg.get("id"),
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "fake", "version": "1"},
                            },
                        },
                    )
                else:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
            else:
                self._json(404, {"error": "not_found"})

    return Handler


@pytest.fixture
def auth_server() -> Iterator[FakeAuthServer]:
    state = FakeAuthServer()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    state.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()


_PRE_REGISTERED_ID = "pre-client"
_PRE_REGISTERED_SECRET = "pre-secret"
_BASIC_PRE_REGISTERED = "Basic " + base64.b64encode(f"{_PRE_REGISTERED_ID}:{_PRE_REGISTERED_SECRET}".encode()).decode()


# Authorization servers that advertise one client-authentication method each, and where their token endpoint is.
_SECRET_SERVERS: dict[str, tuple[list[str], str]] = {
    "secret": (["client_secret_basic"], "/token-secret"),
    "secret-post": (["client_secret_post"], "/token-post"),
    "secret-neither": (["private_key_jwt"], "/token"),
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _browser(auth_url: str) -> str:
    """What a user agent does with the authorization URL: follow it once and report where it was sent."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(auth_url, timeout=10)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            return str(exc.headers["Location"])
        raise
    raise AssertionError("authorization endpoint did not redirect")


def _oauth(
    server: FakeAuthServer, store_path: Path, redirect: mcp_auth.RedirectHandler | None = None
) -> mcp_auth.OAuthClient:
    return mcp_auth.OAuthClient(
        f"{server.base}/mcp",
        client_id="strata-test",
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=redirect or _browser,
        store=mcp_auth.TokenStore(store_path),
        timeout=10.0,
    )


def test_sign_in_runs_pkce_and_resource_indicators(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    client = mcp.McpHttpClient(f"{auth_server.base}/mcp", timeout=10.0, auth=_oauth(auth_server, tmp_path / "t.json"))
    result = client.initialize()
    assert result["protocolVersion"] == "2025-11-25"
    # The authorization request carried an S256 challenge and the resource, exactly as the server published it.
    authz = auth_server.authorize_requests[0]
    assert authz["code_challenge_method"] == "S256"
    assert authz["resource"] == f"{auth_server.base}/mcp"
    # The token request sent the matching verifier and the same resource.
    token_req = auth_server.token_requests[0]
    assert token_req["grant_type"] == "authorization_code"
    assert token_req["resource"] == f"{auth_server.base}/mcp"
    assert token_req["code_verifier"]


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows ignores POSIX mode bits (os.open's mode is advisory there); the file is protected by the profile ACL",
)
def test_token_file_is_mode_600(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "tokens.json"
    _oauth(auth_server, store_path).sign_in()
    assert stat.S_IMODE(os.stat(store_path).st_mode) == 0o600


def test_tokens_are_stored_and_reused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "tokens.json"
    _oauth(auth_server, store_path).sign_in()
    # A second client finds the stored token and does not sign in again.
    before = len(auth_server.authorize_requests)
    assert _oauth(auth_server, store_path).access_token() in auth_server.access_tokens
    assert len(auth_server.authorize_requests) == before


def test_expired_token_is_refreshed_without_a_browser(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "tokens.json"
    oauth = _oauth(auth_server, store_path)
    first = oauth.sign_in()
    # Make the stored token look expired, keeping its refresh token.
    mcp_auth.TokenStore(store_path).save(
        mcp_auth.OAuthTokens(first.access_token, "Bearer", time.time() - 1, first.refresh_token, None)
    )
    before = len(auth_server.authorize_requests)
    token = _oauth(auth_server, store_path).access_token()
    assert token != first.access_token
    assert token in auth_server.access_tokens
    assert len(auth_server.authorize_requests) == before  # refreshed, not a new sign-in
    assert auth_server.token_requests[-1]["grant_type"] == "refresh_token"


def test_refused_refresh_falls_back_to_sign_in(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "tokens.json"
    mcp_auth.TokenStore(store_path).save(mcp_auth.OAuthTokens("old", "Bearer", time.time() - 1, "revoked", None))
    token = _oauth(auth_server, store_path).access_token()
    assert token in auth_server.access_tokens
    assert auth_server.token_requests[-1]["grant_type"] == "authorization_code"


def test_mcp_401_triggers_one_sign_in_and_retry(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    # A stored token the server does not know, with no expiry, so the client uses it. The server refuses it with 401,
    # the client signs in once, and the retry carries the new token.
    store_path = tmp_path / "t.json"
    mcp_auth.TokenStore(store_path).save(mcp_auth.OAuthTokens("stale", "Bearer", None, None, None))
    client = mcp.McpHttpClient(f"{auth_server.base}/mcp", timeout=10.0, auth=_oauth(auth_server, store_path))
    client.initialize()
    # The stale token was refused, so the discovery probe was sent twice around one sign-in.
    assert auth_server.mcp_calls[:2] == ["server/discover", "server/discover"]
    assert len(auth_server.authorize_requests) == 1
    assert "initialize" in auth_server.mcp_calls


def test_401_refreshes_with_the_stored_refresh_token_before_signing_in(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    store_path = tmp_path / "t.json"
    first = _oauth(auth_server, store_path).sign_in()
    # Keep the refresh token, but store an access token the server no longer accepts and that never expires.
    mcp_auth.TokenStore(store_path).save(mcp_auth.OAuthTokens("stale", "Bearer", None, first.refresh_token, None))
    client = mcp.McpHttpClient(f"{auth_server.base}/mcp", timeout=10.0, auth=_oauth(auth_server, store_path))
    client.initialize()
    assert len(auth_server.authorize_requests) == 1  # only the first sign-in: the 401 was cured by a refresh
    assert auth_server.token_requests[-1]["grant_type"] == "refresh_token"


def test_redirect_with_wrong_state_is_refused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    def forged(auth_url: str) -> str:
        return _browser(auth_url).replace("state=", "state=forged-")

    with pytest.raises(mcp_auth.McpAuthError, match="state"):
        _oauth(auth_server, tmp_path / "t.json", redirect=forged).sign_in()


def test_redirect_with_wrong_iss_is_refused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    def other_issuer(auth_url: str) -> str:
        # The server put its own iss in the redirect; swap it, so the wrong one is the only iss the client sees.
        landed = _browser(auth_url)
        return landed.split("&iss=")[0] + "&iss=https%3A%2F%2Fevil.example.com"

    with pytest.raises(mcp_auth.McpAuthError, match="iss"):
        _oauth(auth_server, tmp_path / "t.json", redirect=other_issuer).sign_in()


def test_redirect_without_iss_is_refused_when_server_promises_it(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    auth_server.iss_in_redirect = False
    with pytest.raises(mcp_auth.McpAuthError, match="iss"):
        _oauth(auth_server, tmp_path / "t.json").sign_in()


def test_user_refusal_is_reported(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    def refused(auth_url: str) -> str:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_url).query)
        return f"{params['redirect_uri'][0]}?error=access_denied&error_description=no&state={params['state'][0]}"

    with pytest.raises(mcp_auth.McpAuthError, match="access_denied"):
        _oauth(auth_server, tmp_path / "t.json", redirect=refused).sign_in()


def test_protected_resource_metadata_missing_is_an_error(tmp_path: Path) -> None:
    # Nothing answers on this port's well-known paths, so discovery reports that rather than guessing an issuer.
    with pytest.raises(mcp_auth.McpAuthError):
        mcp_auth.discover_protected_resource("http://127.0.0.1:9/mcp", timeout=2.0)


def _secret_server(base: str, name: str, methods: list[str], token_path: str) -> mcp_auth.AuthorizationServer:
    return mcp_auth.AuthorizationServer(
        issuer=f"{base}/{name}",
        authorization_endpoint=f"{base}/authorize",
        token_endpoint=f"{base}{token_path}",
        code_challenge_methods=("S256",),
        iss_parameter_supported=False,
        token_endpoint_auth_methods=tuple(methods),
    )


def _pre_registered(auth_server: FakeAuthServer, tmp_path: Path, secret: str | None) -> mcp_auth.OAuthClient:
    return mcp_auth.OAuthClient(
        f"{auth_server.base}/mcp",
        client_id=_PRE_REGISTERED_ID,
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(tmp_path / "t.json"),
        timeout=10.0,
        client_secret=secret,
    )


def test_client_secret_is_sent_as_basic_when_the_server_advertises_it(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    oauth = _pre_registered(auth_server, tmp_path, _PRE_REGISTERED_SECRET)
    server = _secret_server(auth_server.base, "secret", ["client_secret_basic"], "/token-secret")
    fields, basic = oauth._client_auth(server, {"grant_type": "client_credentials"})
    assert basic == (_PRE_REGISTERED_ID, _PRE_REGISTERED_SECRET)
    assert "client_secret" not in fields  # never both methods at once
    tokens = oauth._token_response(server.token_endpoint, fields, basic=basic)  # the endpoint rejects anything else
    assert tokens.access_token in auth_server.access_tokens


def test_client_secret_goes_in_the_body_when_only_post_is_advertised(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    oauth = _pre_registered(auth_server, tmp_path, _PRE_REGISTERED_SECRET)
    server = _secret_server(auth_server.base, "secret-post", ["client_secret_post"], "/token-post")
    fields, basic = oauth._client_auth(server, {"grant_type": "client_credentials"})
    assert basic is None
    assert fields["client_secret"] == _PRE_REGISTERED_SECRET
    tokens = oauth._token_response(server.token_endpoint, fields, basic=basic)
    assert tokens.access_token in auth_server.access_tokens


def test_wrong_client_secret_is_refused_as_invalid_client(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = _pre_registered(auth_server, tmp_path, "not-the-secret")
    server = _secret_server(auth_server.base, "secret", ["client_secret_basic"], "/token-secret")
    fields, basic = oauth._client_auth(server, {"grant_type": "client_credentials"})
    with pytest.raises(mcp_auth.McpTokenRejected, match="invalid_client") as caught:
        oauth._token_response(server.token_endpoint, fields, basic=basic)
    assert caught.value.error == "invalid_client"


def test_public_client_sends_no_secret(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = _pre_registered(auth_server, tmp_path, None)
    server = _secret_server(auth_server.base, "secret", ["client_secret_basic"], "/token-secret")
    fields = {"grant_type": "client_credentials"}
    assert oauth._client_auth(server, fields) == (fields, None)


def test_server_advertising_no_secret_method_is_an_error(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = _pre_registered(auth_server, tmp_path, _PRE_REGISTERED_SECRET)
    server = _secret_server(auth_server.base, "secret-neither", ["private_key_jwt"], "/token")
    with pytest.raises(mcp_auth.McpAuthError, match="neither"):
        oauth._client_auth(server, {"grant_type": "client_credentials"})


def test_metadata_without_method_list_defaults_to_basic(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    # RFC 8414 section 2: an absent token_endpoint_auth_methods_supported means client_secret_basic.
    oauth = _pre_registered(auth_server, tmp_path, _PRE_REGISTERED_SECRET)
    server = _secret_server(auth_server.base, "secret", [], "/token-secret")
    _, basic = oauth._client_auth(server, {"grant_type": "client_credentials"})
    assert basic == (_PRE_REGISTERED_ID, _PRE_REGISTERED_SECRET)


def _dynamic(auth_server: FakeAuthServer, store_path: Path) -> mcp_auth.OAuthClient:
    return mcp_auth.OAuthClient(
        f"{auth_server.base}/mcp",
        client_id=None,
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(store_path),
        timeout=10.0,
    )


def test_dynamic_registration_is_used_when_no_client_id_is_configured(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    store_path = tmp_path / "t.json"
    _dynamic(auth_server, store_path).sign_in()
    assert len(auth_server.registrations) == 1
    assert auth_server.registrations[0]["redirect_uris"] == ["http://127.0.0.1:9/callback"]
    assert auth_server.registrations[0]["token_endpoint_auth_method"] == "none"  # a public client: PKCE, no secret
    issued = auth_server.authorize_requests[-1]["client_id"]
    assert issued.startswith("dcr-")
    assert auth_server.token_requests[-1]["client_id"] == issued
    assert mcp_auth.TokenStore(store_path).load_registration() == mcp_auth.ClientRegistration(
        issued, None, issuer=auth_server.base, redirect_uri="http://127.0.0.1:9/callback"
    )


def test_registered_client_is_reused_from_the_store(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "t.json"
    first = _dynamic(auth_server, store_path)
    first.sign_in()
    issued = auth_server.authorize_requests[-1]["client_id"]
    # A new process with the same store must not register again: each registration is a new client at the server.
    _dynamic(auth_server, store_path).handle_unauthorized(None)
    assert len(auth_server.registrations) == 1
    assert auth_server.token_requests[-1]["client_id"] == issued  # the later refresh used the stored client ID


def test_registration_for_another_issuer_is_not_reused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    # The ID below was issued by some other authorization server: sending it to this one would fail every sign-in.
    store_path = tmp_path / "t.json"
    mcp_auth.TokenStore(store_path).save_registration(
        mcp_auth.ClientRegistration(
            "from-elsewhere", None, issuer="http://other.example", redirect_uri="http://127.0.0.1:9/callback"
        )
    )
    _dynamic(auth_server, store_path).sign_in()
    assert len(auth_server.registrations) == 1
    assert auth_server.authorize_requests[-1]["client_id"].startswith("dcr-")


def test_registration_for_another_redirect_uri_is_not_reused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    # The server holds the registered redirect URIs, so an ID registered for another one is refused at authorization.
    store_path = tmp_path / "t.json"
    mcp_auth.TokenStore(store_path).save_registration(
        mcp_auth.ClientRegistration("old-callback", None, issuer=auth_server.base, redirect_uri="http://127.0.0.1:7/cb")
    )
    _dynamic(auth_server, store_path).sign_in()
    assert len(auth_server.registrations) == 1
    assert auth_server.authorize_requests[-1]["client_id"].startswith("dcr-")


def test_no_client_id_and_no_registration_endpoint_is_an_error(tmp_path: Path) -> None:
    server = mcp_auth.AuthorizationServer(
        issuer="http://127.0.0.1:9",
        authorization_endpoint="http://127.0.0.1:9/authorize",
        token_endpoint="http://127.0.0.1:9/token",
        code_challenge_methods=("S256",),
        iss_parameter_supported=False,
        token_endpoint_auth_methods=(),
    )
    oauth = mcp_auth.OAuthClient(
        "http://127.0.0.1:9/mcp",
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(tmp_path / "t.json"),
    )
    with pytest.raises(mcp_auth.McpAuthError, match="registration endpoint"):
        oauth._client(server)


def test_client_secret_without_a_client_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="needs a client_id"):
        mcp_auth.OAuthClient(
            "http://127.0.0.1:9/mcp",
            redirect_uri="http://127.0.0.1:9/callback",
            redirect_handler=_browser,
            store=mcp_auth.TokenStore(tmp_path / "t.json"),
            client_secret="orphan",
        )


def test_scope_from_challenge_reads_the_scope_parameter() -> None:
    assert mcp_auth.scope_from_challenge('Bearer scope="files:read files:write", error="insufficient_scope"') == (
        "files:read files:write"
    )
    assert mcp_auth.scope_from_challenge('Bearer error="insufficient_scope"') is None
    assert mcp_auth.scope_from_challenge('Bearer scope=""') is None
    assert mcp_auth.scope_from_challenge(None) is None


def test_scope_precedence_is_challenge_then_caller_then_published(tmp_path: Path) -> None:
    published = mcp_auth.ProtectedResource("http://127.0.0.1:9/mcp", ("http://127.0.0.1:9",), ("a", "b"))
    bare = mcp_auth.ProtectedResource("http://127.0.0.1:9/mcp", ("http://127.0.0.1:9",), ())
    store = mcp_auth.TokenStore(tmp_path / "t.json")
    challenged = 'Bearer scope="from-challenge"'
    caller = mcp_auth.OAuthClient(
        "http://127.0.0.1:9/mcp",
        client_id="c",
        redirect_uri="http://127.0.0.1:9/cb",
        redirect_handler=_browser,
        store=store,
        scope="from-caller",
    )
    assert caller._scope_for(published, challenged) == "from-challenge"
    assert caller._scope_for(published, None) == "from-caller"
    plain = mcp_auth.OAuthClient(
        "http://127.0.0.1:9/mcp",
        client_id="c",
        redirect_uri="http://127.0.0.1:9/cb",
        redirect_handler=_browser,
        store=store,
    )
    assert plain._scope_for(published, None) == "a b"  # what the resource publishes
    assert plain._scope_for(bare, None) is None  # no scope parameter at all


def test_insufficient_scope_signs_in_again_for_the_challenged_scope(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    store_path = tmp_path / "t.json"
    oauth = _oauth(auth_server, store_path)
    oauth.sign_in()
    before = len(auth_server.authorize_requests)
    # The stored refresh token would keep the old scope, so the step-up skips it and signs in for the new one.
    oauth.handle_unauthorized('Bearer scope="files:write", error="insufficient_scope"', insufficient_scope=True)
    assert len(auth_server.authorize_requests) == before + 1
    assert auth_server.authorize_requests[-1]["scope"] == "files:write"
    assert auth_server.token_requests[-1]["grant_type"] == "authorization_code"


def test_client_metadata_url_is_the_client_id_where_the_server_supports_it(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    store_path = tmp_path / "t.json"
    metadata_url = "https://client.example/metadata.json"
    oauth = mcp_auth.OAuthClient(
        f"{auth_server.base}/mcp",
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(store_path),
        timeout=10.0,
        client_metadata_url=metadata_url,
    )
    oauth.sign_in()
    assert auth_server.authorize_requests[-1]["client_id"] == metadata_url
    assert auth_server.registrations == []  # the document replaces registration, so nothing is registered
    assert mcp_auth.TokenStore(store_path).load_registration() is None


def test_client_metadata_url_must_be_https_or_loopback(tmp_path: Path) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="Client ID metadata URL"):
        mcp_auth.OAuthClient(
            "http://127.0.0.1:9/mcp",
            redirect_uri="http://127.0.0.1:9/cb",
            redirect_handler=_browser,
            store=mcp_auth.TokenStore(tmp_path / "t.json"),
            client_metadata_url="http://client.example/m.json",
        )


def test_server_without_resource_metadata_is_its_own_authorization_server(auth_server: FakeAuthServer) -> None:
    # 2025-03-26: nothing publishes protected resource metadata, so the server's origin is the authorization base.
    oauth = mcp_auth.OAuthClient(
        f"{auth_server.base}/nothing/mcp",
        client_id="c",
        redirect_uri="http://127.0.0.1:9/cb",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(Path("/nonexistent/unused.json")),
        timeout=10.0,
    )
    resource = oauth._discover_resource(None)
    assert resource.authorization_servers == (auth_server.base,)
    assert oauth._legacy is True


def test_legacy_defaults_fill_in_endpoints_when_no_metadata_is_published(auth_server: FakeAuthServer) -> None:
    server = mcp_auth.discover_authorization_server(f"{auth_server.base}/nowhere", timeout=5.0, legacy_defaults=True)
    assert server.authorization_endpoint == f"{auth_server.base}/nowhere/authorize"
    assert server.token_endpoint == f"{auth_server.base}/nowhere/token"
    assert server.registration_endpoint == f"{auth_server.base}/nowhere/register"
    assert server.code_challenge_methods == ("S256",)


def test_pkce_pair_is_s256_of_verifier() -> None:
    verifier, challenge = mcp_auth.pkce_pair()
    assert 43 <= len(verifier) <= 128
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    assert challenge == expected


def test_token_store_round_trip(tmp_path: Path) -> None:
    store = mcp_auth.TokenStore(tmp_path / "sub" / "t.json")
    assert store.load() is None
    tokens = mcp_auth.OAuthTokens("a", "Bearer", None, "r", "s")
    store.save(tokens)
    assert store.load() == tokens
    store.clear()
    assert store.load() is None


def test_store_rejects_corrupt_and_tokenless_files(tmp_path: Path) -> None:
    store = mcp_auth.TokenStore(tmp_path / "t.json")
    (tmp_path / "t.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(mcp_auth.McpAuthError, match="unreadable"):
        store.load()
    (tmp_path / "t.json").write_text(json.dumps({"refresh_token": "r"}), encoding="utf-8")
    with pytest.raises(mcp_auth.McpAuthError, match="no access_token"):
        store.load()


def test_tokens_keep_expiry_and_refresh_token_on_the_wire() -> None:
    raw = {"access_token": "a", "expires_at": 12.5, "refresh_token": "r", "scope": "s"}
    tokens = mcp_auth.OAuthTokens.from_wire(raw)
    assert tokens.expires_at == 12.5
    assert tokens.refresh_token == "r"
    assert tokens.token_type == "Bearer"
    assert tokens.to_wire() == {
        "access_token": "a",
        "token_type": "Bearer",
        "expires_at": 12.5,
        "refresh_token": "r",
        "scope": "s",
        "issuer": None,
    }


def test_protected_resource_without_servers_is_an_error(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="no authorization_servers"):
        mcp_auth.discover_protected_resource(f"{auth_server.base}/no-servers/mcp", timeout=5.0)


def test_www_authenticate_resource_metadata_is_tried_first(auth_server: FakeAuthServer) -> None:
    hint = f'Bearer resource_metadata="{auth_server.base}/.well-known/oauth-protected-resource/mcp"'
    resource = mcp_auth.discover_protected_resource(f"{auth_server.base}/mcp", www_authenticate=hint, timeout=5.0)
    assert resource.resource == f"{auth_server.base}/mcp"
    assert resource.authorization_servers == (auth_server.base,)
    assert resource.scopes_supported == ("mcp:tools",)


def test_authorization_server_falls_back_to_openid_with_a_path(auth_server: FakeAuthServer) -> None:
    # RFC 8414 with a path tries the oauth-authorization-server path first (404 here), then OpenID discovery.
    server = mcp_auth.discover_authorization_server(f"{auth_server.base}/tenant1", timeout=5.0)
    assert server.issuer == f"{auth_server.base}/tenant1"
    assert server.token_endpoint == f"{auth_server.base}/token"


def test_authorization_server_metadata_without_token_endpoint_is_an_error(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="token_endpoint"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/no-token-endpoint", timeout=5.0)


def test_authorization_server_not_found_anywhere_is_an_error(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="No authorization server metadata"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/nowhere", timeout=5.0)


def test_non_object_metadata_counts_as_missing(auth_server: FakeAuthServer) -> None:
    # A JSON array at the well-known path is not metadata: the client moves on, and with nothing else it reports absence.
    with pytest.raises(mcp_auth.McpAuthError, match="No authorization server metadata"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/list", timeout=5.0)


def test_server_error_on_metadata_is_reported_not_skipped(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="HTTP 500"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/fails", timeout=5.0)


def test_token_response_needs_an_access_token(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = _oauth(auth_server, tmp_path / "t.json")
    with pytest.raises(mcp_auth.McpAuthError, match="no access_token"):
        oauth._token_response(f"{auth_server.base}/token-empty", {"grant_type": "refresh_token"})
    with pytest.raises(mcp_auth.McpAuthError, match="did not return a JSON object"):
        oauth._token_response(f"{auth_server.base}/token-list", {"grant_type": "refresh_token"})
    with pytest.raises(mcp_auth.McpAuthError, match="HTTP 400"):
        oauth._token_response(f"{auth_server.base}/token-refused", {"grant_type": "refresh_token"})


def test_refresh_without_a_new_refresh_token_keeps_the_old_one(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "t.json"
    auth_server.issue_refresh = False
    first = _oauth(auth_server, store_path).sign_in()
    assert first.refresh_token is None  # the server issued none on sign-in
    mcp_auth.TokenStore(store_path).save(
        mcp_auth.OAuthTokens(first.access_token, "Bearer", time.time() - 1, "kept", None)
    )
    auth_server.refresh_tokens["kept"] = first.access_token
    refreshed = _oauth(auth_server, store_path).access_token()
    assert refreshed in auth_server.access_tokens
    assert mcp_auth.TokenStore(store_path).load() is not None
    assert mcp_auth.TokenStore(store_path).load().refresh_token == "kept"  # type: ignore[union-attr]


def test_client_needs_an_http_url_and_a_redirect(tmp_path: Path) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="http"):
        mcp_auth.OAuthClient(
            "ftp://x/mcp",
            client_id="c",
            redirect_uri="http://127.0.0.1/cb",
            redirect_handler=_browser,
            store=mcp_auth.TokenStore(tmp_path / "t.json"),
        )


def test_authorization_server_that_is_not_json_is_an_error(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="did not return JSON"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/text", timeout=5.0)


def test_unparseable_www_authenticate_hint_falls_back_to_well_known(auth_server: FakeAuthServer) -> None:
    resource = mcp_auth.discover_protected_resource(
        f"{auth_server.base}/mcp", www_authenticate="Bearer realm=x", timeout=5.0
    )
    assert resource.authorization_servers == (auth_server.base,)


def test_dead_www_authenticate_hint_falls_back_to_well_known(auth_server: FakeAuthServer) -> None:
    hint = f'Bearer resource_metadata="{auth_server.base}/gone"'
    resource = mcp_auth.discover_protected_resource(f"{auth_server.base}/mcp", www_authenticate=hint, timeout=5.0)
    assert resource.authorization_servers == (auth_server.base,)


def test_no_protected_resource_metadata_anywhere_is_an_error(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="No protected resource metadata"):
        mcp_auth.discover_protected_resource(f"{auth_server.base}/nothing/mcp", timeout=5.0)


def test_handle_unauthorized_replaces_the_stored_token(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "t.json"
    oauth = _oauth(auth_server, store_path)
    old = oauth.sign_in()
    oauth.handle_unauthorized(None)
    new = mcp_auth.TokenStore(store_path).load()
    assert new is not None
    assert new.access_token != old.access_token
    assert new.access_token in auth_server.access_tokens


def test_server_without_pkce_s256_is_refused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = mcp_auth.OAuthClient(
        f"{auth_server.base}/nopkce/mcp",
        client_id="strata-test",
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(tmp_path / "t.json"),
        timeout=5.0,
    )
    with pytest.raises(mcp_auth.McpAuthError, match="PKCE"):
        oauth.sign_in()


def test_scope_is_sent_in_the_authorization_request(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    oauth = mcp_auth.OAuthClient(
        f"{auth_server.base}/mcp",
        client_id="strata-test",
        redirect_uri="http://127.0.0.1:9/callback",
        redirect_handler=_browser,
        store=mcp_auth.TokenStore(tmp_path / "t.json"),
        scope="mcp:tools",
        timeout=5.0,
    )
    oauth.sign_in()
    assert auth_server.authorize_requests[-1]["scope"] == "mcp:tools"


def test_redirect_without_a_code_is_refused(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    def no_code(auth_url: str) -> str:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_url).query)
        issuer = urllib.parse.quote(auth_server.base, safe="")
        return f"{params['redirect_uri'][0]}?state={params['state'][0]}&iss={issuer}"

    with pytest.raises(mcp_auth.McpAuthError, match="no code"):
        _oauth(auth_server, tmp_path / "t.json", redirect=no_code).sign_in()


def test_resource_that_differs_from_the_mcp_url_is_refused(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="is for"):
        mcp_auth.discover_protected_resource(f"{auth_server.base}/mismatch/mcp", timeout=5.0)


def test_authorization_server_naming_another_issuer_is_refused(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="names issuer"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/wrongiss", timeout=5.0)


def test_authorization_server_metadata_without_an_issuer_is_refused(auth_server: FakeAuthServer) -> None:
    # Without a declared issuer there is nothing to check the redirect's `iss` against.
    with pytest.raises(mcp_auth.McpAuthError, match="has no issuer"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/noissuer", timeout=5.0)


def test_issuer_is_compared_exactly_not_after_slash_normalisation(auth_server: FakeAuthServer) -> None:
    with pytest.raises(mcp_auth.McpAuthError, match="names issuer"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/slash", timeout=5.0)


def test_authorization_endpoint_over_plain_http_is_refused_before_any_redirect(auth_server: FakeAuthServer) -> None:
    # The user would type their credentials into this page, so a remote http endpoint must never reach the browser.
    with pytest.raises(mcp_auth.McpAuthError, match="Authorization endpoint"):
        mcp_auth.discover_authorization_server(f"{auth_server.base}/plainhttp", timeout=5.0)


def test_concurrent_refreshes_spend_the_refresh_token_once(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    # The fake server rotates refresh tokens. Four clients on one token file all find it expired at once: with the
    # file lock, one refresh happens and the others read its fresh tokens. Without it, the losers would be refused
    # (`invalid_grant`) and would sign in again.
    store_path = tmp_path / "t.json"
    first = _oauth(auth_server, store_path).sign_in()
    mcp_auth.TokenStore(store_path).save(
        mcp_auth.OAuthTokens(first.access_token, "Bearer", time.time() - 1, first.refresh_token, None)
    )
    sign_ins_before = len(auth_server.authorize_requests)
    refreshes_before = sum(1 for form in auth_server.token_requests if form["grant_type"] == "refresh_token")
    clients = [_oauth(auth_server, store_path) for _ in range(4)]
    barrier = threading.Barrier(len(clients))
    results: list[str] = []
    errors: list[Exception] = []
    results_lock = threading.Lock()

    def run(client: mcp_auth.OAuthClient) -> None:
        try:
            barrier.wait(timeout=10)
            token = client.access_token()
            with results_lock:
                results.append(token)
        except Exception as exc:  # collected and re-raised in the test, so a worker's failure is not swallowed
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=run, args=(client,)) for client in clients]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert len(results) == len(clients)
    assert len(set(results)) == 1  # everyone got the one token the single refresh produced
    assert len(auth_server.authorize_requests) == sign_ins_before  # nobody fell back to a browser sign-in
    refreshes = sum(1 for form in auth_server.token_requests if form["grant_type"] == "refresh_token")
    assert refreshes == refreshes_before + 1
    assert mcp_auth.TokenStore(store_path).load() is not None


def test_plain_http_to_a_remote_host_is_refused_before_any_request(tmp_path: Path) -> None:
    # Refused before a socket is opened: a metadata URL that is not https and not loopback must never be fetched.
    with pytest.raises(mcp_auth.McpAuthError, match="must use https"):
        mcp_auth.discover_protected_resource("http://example.com/mcp", timeout=2.0)


def test_redirect_to_an_unsafe_url_is_refused(auth_server: FakeAuthServer) -> None:
    # The first hop is loopback and safe; the redirect it returns is not, and the handler must check it.
    hint = f'Bearer resource_metadata="{auth_server.base}/redirect-away"'
    with pytest.raises(mcp_auth.McpAuthError, match="Redirect target"):
        mcp_auth.discover_protected_resource(f"{auth_server.base}/mcp", www_authenticate=hint, timeout=5.0)


def test_corrupt_token_file_is_replaced_by_a_fresh_sign_in(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "t.json"
    store_path.write_text("{truncated", encoding="utf-8")
    token = _oauth(auth_server, store_path).access_token()
    assert token in auth_server.access_tokens
    assert mcp_auth.TokenStore(store_path).load() is not None


def test_refresh_refused_for_another_reason_keeps_the_stored_tokens(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    # `invalid_client` does not mean the refresh token is dead, so it is reported and the stored tokens are kept.
    store_path = tmp_path / "t.json"
    mcp_auth.TokenStore(store_path).save(mcp_auth.OAuthTokens("old", "Bearer", time.time() - 1, "broken", None))
    with pytest.raises(mcp_auth.McpTokenRejected, match="invalid_client") as caught:
        _oauth(auth_server, store_path).access_token()
    assert caught.value.error == "invalid_client"
    assert mcp_auth.TokenStore(store_path).load() is not None


def test_failed_sign_in_during_a_401_surfaces_as_mcp_error(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    def refused(auth_url: str) -> str:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_url).query)
        return f"{params['redirect_uri'][0]}?error=access_denied&state={params['state'][0]}"

    client = mcp.McpHttpClient(
        f"{auth_server.base}/mcp", timeout=10.0, auth=_oauth(auth_server, tmp_path / "t.json", redirect=refused)
    )
    with pytest.raises(mcp.McpError, match="sign-in failed"):
        client.initialize()


def test_failed_sign_in_during_discovery_is_not_retried_as_a_protocol_fallback(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    # Discovery gets the 401, the sign-in is refused, and the error must reach the caller. Before the fix the discover
    # fallback caught it and ran initialize, which would sign in a second time.
    def refused(auth_url: str) -> str:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_url).query)
        return f"{params['redirect_uri'][0]}?error=access_denied&state={params['state'][0]}"

    client = mcp.McpHttpClient(
        f"{auth_server.base}/mcp", timeout=10.0, auth=_oauth(auth_server, tmp_path / "t.json", redirect=refused)
    )
    with pytest.raises(mcp.McpSignInError):
        client.initialize()
    assert "initialize" not in auth_server.mcp_calls
    assert len(auth_server.authorize_requests) == 0


def test_scope_from_challenge_accepts_token_and_quoted_values_by_exact_name() -> None:
    # RFC 6750 section 3: a bare token is a valid auth-param value, and parameter names do not match as substrings.
    assert mcp_auth.scope_from_challenge('Bearer error="insufficient_scope", scope=write') == "write"
    assert mcp_auth.scope_from_challenge('Bearer error="insufficient_scope",scope=write') == "write"
    assert mcp_auth.scope_from_challenge('Bearer resource_scope="x"') is None
    assert mcp_auth.scope_from_challenge('Bearer xscope="x", scope=y') == "y"
    assert mcp_auth.scope_from_challenge('Bearer SCOPE="files:read"') == "files:read"
    assert mcp_auth.scope_from_challenge("Bearer scope=") is None


def test_renew_never_signs_in_and_refreshes_only_an_expired_token(auth_server: FakeAuthServer, tmp_path: Path) -> None:
    store_path = tmp_path / "tokens.json"
    oauth = _oauth(auth_server, store_path)
    assert oauth.renew_access_token() is None  # nothing stored: no browser, no sign-in
    assert auth_server.authorize_requests == []
    first = oauth.sign_in()
    assert oauth.renew_access_token() == first.access_token  # fresh: returned as stored
    mcp_auth.TokenStore(store_path).save(
        mcp_auth.OAuthTokens(first.access_token, "Bearer", time.time() - 1, first.refresh_token, None)
    )
    renewed = oauth.renew_access_token()
    assert renewed is not None
    assert renewed != first.access_token
    assert auth_server.token_requests[-1]["grant_type"] == "refresh_token"
    assert len(auth_server.authorize_requests) == 1


def test_refresh_token_is_not_sent_to_an_authorization_server_that_did_not_issue_it(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    # The stored tokens name another issuer, so the refresh token must not reach this one. The client signs in instead.
    store_path = tmp_path / "tokens.json"
    oauth = _oauth(auth_server, store_path)
    first = oauth.sign_in()
    mcp_auth.TokenStore(store_path).save(
        mcp_auth.OAuthTokens(
            first.access_token, "Bearer", time.time() - 1, first.refresh_token, None, issuer="https://elsewhere.example"
        )
    )
    before = len(auth_server.authorize_requests)
    token = _oauth(auth_server, store_path).access_token()
    assert token in auth_server.access_tokens
    assert all(req.get("refresh_token") != first.refresh_token for req in auth_server.token_requests[1:])
    assert len(auth_server.authorize_requests) == before + 1  # a fresh sign-in, not a refresh


def test_handle_unauthorized_returns_a_token_too_close_to_expiry_for_peek(
    auth_server: FakeAuthServer, tmp_path: Path
) -> None:
    # A token that expires inside the skew window is refused by peek_access_token, yet the 401 retry must still get it.
    auth_server.expires_in = 20
    oauth = _oauth(auth_server, tmp_path / "tokens.json")
    token = oauth.handle_unauthorized(None)
    assert token in auth_server.access_tokens
    assert oauth.peek_access_token() is None
