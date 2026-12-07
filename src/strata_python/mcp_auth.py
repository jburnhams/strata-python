"""OAuth 2.1 sign-in for `McpHttpClient`: protected-resource and authorization-server discovery, PKCE, token refresh.

The MCP authorization spec (2025-11-25 and 2026-07-28) asks a client to find the resource's authorization server
(RFC 9728), read its metadata (RFC 8414 or OpenID discovery), run the authorization code flow with PKCE (S256) and
RFC 8707 `resource` indicators, then send the access token as a bearer on every request. This module does that
with the standard library only, so apps keep the one dependency they have.

Sign-in needs a browser, which a headless service does not have. So the caller passes `redirect_handler`: it gets the
authorization URL, takes the user through it however it can (a browser, a copied link, a loopback server), and
returns the URL the authorization server redirected to. The client checks `state` and `iss` on that URL itself.

Tokens live in a `TokenStore` (a JSON file written mode 600), so a sign-in survives a restart and a refresh token is
not kept in code or the repo.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from strata_python import oslib

# Clock skew allowance: refresh a token this many seconds before it expires, so a request does not race the expiry.
_EXPIRY_SKEW_S = 30.0
_PKCE_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
_WWW_AUTH_RESOURCE_METADATA = re.compile(r'resource_metadata="([^"]+)"')
# RFC 6750 section 3: auth-param values are either quoted strings or bare tokens (`scope=write`), and parameter names
# are case-insensitive. The leading boundary keeps `xscope=` and `resource_scope=` from matching.
_WWW_AUTH_SCOPE = re.compile(r'(?:^|[\s,])scope=(?:"([^"]*)"|([^\s,"]+))', re.IGNORECASE)


class McpAuthError(RuntimeError):
    """Sign-in or token handling failed: discovery found nothing, the redirect was wrong, or the server refused."""


class _NoResourceMetadata(McpAuthError):
    """No protected resource metadata anywhere: a 2025-03-26 server, which is its own authorization server."""


class _NoAuthServerMetadata(McpAuthError):
    """No authorization server metadata anywhere at the issuer."""


class McpTokenRejected(McpAuthError):
    """The token endpoint answered 4xx with an OAuth error body. `error` is its `error` code (`invalid_grant`, ...).

    Only `invalid_grant` means the refresh token itself is gone. Other codes (a bad client, a bad request) are not
    cured by signing in again, so the caller must not clear the stored tokens on them.
    """

    def __init__(self, message: str, error: str | None) -> None:
        super().__init__(message)
        self.error = error


@dataclass(frozen=True)
class OAuthTokens:
    access_token: str
    token_type: str
    expires_at: float | None
    refresh_token: str | None
    scope: str | None
    # The authorization server that issued these tokens. A refresh token is sent only to that server: None means the
    # file predates this field, and is trusted as before.
    issuer: str | None = None

    def is_fresh(self, now: float) -> bool:
        return self.expires_at is None or now < self.expires_at - _EXPIRY_SKEW_S

    def to_wire(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "token_type": self.token_type,
            "expires_at": self.expires_at,
            "refresh_token": self.refresh_token,
            "scope": self.scope,
            "issuer": self.issuer,
        }

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> OAuthTokens:
        expires = raw.get("expires_at")
        return cls(
            access_token=str(raw["access_token"]),
            token_type=str(raw.get("token_type") or "Bearer"),
            expires_at=float(expires) if isinstance(expires, (int, float)) else None,
            refresh_token=str(raw["refresh_token"]) if raw.get("refresh_token") else None,
            scope=str(raw["scope"]) if raw.get("scope") else None,
            issuer=str(raw["issuer"]) if raw.get("issuer") else None,
        )


class TokenStore:
    """One JSON file of tokens. Written atomically with mode 600: the refresh token is as sensitive as a password."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> OAuthTokens | None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except json.JSONDecodeError as exc:
            # A file that is corrupt (a crash mid-write, a hand edit) is a damaged cache, not a permission problem.
            raise McpAuthError(f"Token file {self.path} is unreadable: {exc}") from exc
        if not isinstance(raw, dict) or "access_token" not in raw:
            raise McpAuthError(f"Token file {self.path} has no access_token.")
        return OAuthTokens.from_wire(cast(dict[str, Any], raw))

    def save(self, tokens: OAuthTokens) -> None:
        _write_private_json(self.path, tokens.to_wire())

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def load_registration(self) -> ClientRegistration | None:
        """The client ID that dynamic registration issued, kept next to the tokens. Its secret is as sensitive."""
        path = self._registration_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except json.JSONDecodeError as exc:
            raise McpAuthError(f"Client registration file {path} is unreadable: {exc}") from exc
        if not isinstance(raw, dict):
            raise McpAuthError(f"Client registration file {path} is not a JSON object.")
        wire = cast(dict[str, Any], raw)
        client_id = wire.get("client_id")
        if not isinstance(client_id, str) or not client_id:
            raise McpAuthError(f"Client registration file {path} has no client_id.")
        secret = wire.get("client_secret")
        issuer = wire.get("issuer")
        redirect_uri = wire.get("redirect_uri")
        return ClientRegistration(
            client_id=client_id,
            client_secret=secret if isinstance(secret, str) else None,
            issuer=issuer if isinstance(issuer, str) else None,
            redirect_uri=redirect_uri if isinstance(redirect_uri, str) else None,
        )

    def save_registration(self, registration: ClientRegistration) -> None:
        _write_private_json(
            self._registration_path(),
            {
                "client_id": registration.client_id,
                "client_secret": registration.client_secret,
                "issuer": registration.issuer,
                "redirect_uri": registration.redirect_uri,
            },
        )

    def _registration_path(self) -> Path:
        return self.path.with_name(self.path.name + ".client")


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary name per save: two overlapping saves must not share one file, or the second replace fails.
    # mkstemp creates it 600 from the start, so the secret is never readable by others, even for a moment. POSIX
    # only: on Windows the mode is advisory and the file rests on the user profile's ACL.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


@dataclass(frozen=True)
class ClientRegistration:
    """The client ID this client has at an authorization server: configured by hand, or issued by dynamic registration.

    A client ID means something only at the server that issued it, and only for the redirect URIs it was registered
    with (RFC 7591), so a stored registration records both and is reused only when both still match.
    """

    client_id: str
    client_secret: str | None
    issuer: str | None = None
    redirect_uri: str | None = None


@dataclass(frozen=True)
class ProtectedResource:
    resource: str
    authorization_servers: tuple[str, ...]
    scopes_supported: tuple[str, ...]


@dataclass(frozen=True)
class AuthorizationServer:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    code_challenge_methods: tuple[str, ...]
    iss_parameter_supported: bool
    # RFC 8414: when the metadata omits this, the default is client_secret_basic.
    token_endpoint_auth_methods: tuple[str, ...]
    registration_endpoint: str | None = None
    # When true, the client ID may be an https URL that points at a metadata document (the CIMD draft), which the
    # server fetches. That is preferred over registering, so the client does not register at every server.
    client_id_metadata_document_supported: bool = False


RedirectHandler = Callable[[str], str]
"""Takes the authorization URL, sends the user through it, returns the URL the server redirected to."""

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _require_safe_url(url: str, what: str) -> None:
    """https always; http only to loopback, where a local test server or a dev setup has no TLS.

    Every URL that comes from a server (a metadata hint, an authorization server, a token endpoint) passes here before
    it is fetched, so a hostile server cannot make the client read a file or send a token in plain text.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK_HOSTS):
        return
    raise McpAuthError(f"{what} {url!r} must use https (http is allowed only for loopback).")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Re-checks each redirect target: a safe first URL must not lead to an unsafe second one."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _require_safe_url(newurl, "Redirect target")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirect)


def _get_json(url: str, timeout: float) -> dict[str, Any] | None:
    """The JSON object at `url`, or None when it is missing (404). Other failures raise, since they mean a broken server."""
    _require_safe_url(url, "Metadata URL")
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")  # noqa: S310 - scheme checked above
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise McpAuthError(f"GET {url} answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise McpAuthError(f"GET {url} failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise McpAuthError(f"GET {url} did not return JSON: {exc}") from exc
    return cast(dict[str, Any], body) if isinstance(body, dict) else None


def _post_form(
    url: str, fields: dict[str, str], timeout: float, *, basic: tuple[str, str] | None = None
) -> dict[str, Any]:
    _require_safe_url(url, "Token endpoint")
    data = urllib.parse.urlencode(fields).encode("utf-8")
    headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
    if basic is not None:
        # RFC 6749 section 2.3.1: the id and secret are form-encoded before they are joined and base64'd.
        pair = f"{urllib.parse.quote(basic[0], safe='')}:{urllib.parse.quote(basic[1], safe='')}"
        headers["Authorization"] = "Basic " + base64.b64encode(pair.encode("ascii")).decode("ascii")
    req = urllib.request.Request(  # noqa: S310 - scheme checked above
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        if 400 <= exc.code < 500:
            # RFC 6749 section 5.2: a refused grant is a 400 with an `error` code. Keep the code, so the caller can tell
            # a dead refresh token from a transient or client-side problem.
            code: str | None = None
            parsed: object = None
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(raw)
            if isinstance(parsed, dict):
                error_code: object = cast(dict[str, object], parsed).get("error")
                if isinstance(error_code, str):
                    code = error_code
            raise McpTokenRejected(f"POST {url} refused with HTTP {exc.code}: {raw[:300]}", code) from exc
        raise McpAuthError(f"POST {url} answered HTTP {exc.code}: {raw[:300]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise McpAuthError(f"POST {url} failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        # A proxy or captive-portal page answering 200 with HTML must end as McpAuthError, not a bare ValueError.
        raise McpAuthError(f"POST {url} did not return JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise McpAuthError(f"POST {url} did not return a JSON object.")
    return cast(dict[str, Any], body)


def _origin(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _path_of(url: str) -> str:
    return urllib.parse.urlsplit(url).path.rstrip("/")


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in cast(list[object], value) if isinstance(item, str))


def scope_from_challenge(www_authenticate: str | None) -> str | None:
    """The `scope` parameter of a WWW-Authenticate challenge (RFC 6750 section 3, RFC 9728 section 5.1)."""
    if not www_authenticate:
        return None
    match = _WWW_AUTH_SCOPE.search(www_authenticate)
    if match is None:
        return None
    value = match.group(1) if match.group(1) is not None else match.group(2)
    return value or None


def discover_protected_resource(
    mcp_url: str, *, www_authenticate: str | None = None, timeout: float = 30.0
) -> ProtectedResource:
    """RFC 9728 metadata for the MCP endpoint: the `resource_metadata` URL from a 401 first, then the well-known paths.

    The path-based location comes before the root one, as RFC 9728 orders them. Each candidate must answer JSON, and the
    `resource` in it must be the MCP URL the client calls, which is what the spec's resource indicator is built from.
    """
    candidates: list[str] = []
    if www_authenticate:
        match = _WWW_AUTH_RESOURCE_METADATA.search(www_authenticate)
        if match:
            candidates.append(match.group(1))
    path = _path_of(mcp_url)
    candidates.append(f"{_origin(mcp_url)}/.well-known/oauth-protected-resource{path}")
    candidates.append(f"{_origin(mcp_url)}/.well-known/oauth-protected-resource")
    for url in dict.fromkeys(candidates):  # keep order, drop repeats
        meta = _get_json(url, timeout)
        if meta is None:
            continue
        servers = _strings(meta.get("authorization_servers"))
        if not servers:
            raise McpAuthError(f"Protected resource metadata at {url} names no authorization_servers.")
        # RFC 9728 section 3.3: the resource in the metadata must be the URL the client is calling. Otherwise a token
        # would be requested for one resource and sent to another.
        declared = str(meta.get("resource") or mcp_url)
        if declared.rstrip("/") != mcp_url.rstrip("/"):
            raise McpAuthError(f"Protected resource metadata at {url} is for {declared!r}, not {mcp_url!r}.")
        return ProtectedResource(
            resource=declared,
            authorization_servers=servers,
            scopes_supported=_strings(meta.get("scopes_supported")),
        )
    raise _NoResourceMetadata(f"No protected resource metadata found for {mcp_url}.")


def discover_authorization_server(
    issuer: str, *, timeout: float = 30.0, legacy_defaults: bool = False
) -> AuthorizationServer:
    """RFC 8414 metadata for `issuer`, falling back to OpenID Connect discovery as the spec allows.

    For an issuer with a path, the well-known segment goes between the host and that path (RFC 8414 section 3.1).
    """
    path = _path_of(issuer)
    origin = _origin(issuer)
    candidates = [
        f"{origin}/.well-known/oauth-authorization-server{path}",
        f"{origin}/.well-known/openid-configuration{path}",
    ]
    if path:
        candidates.append(f"{issuer.rstrip('/')}/.well-known/openid-configuration")
    for url in dict.fromkeys(candidates):
        meta = _get_json(url, timeout)
        if meta is None:
            continue
        auth_ep = meta.get("authorization_endpoint")
        token_ep = meta.get("token_endpoint")
        if not isinstance(auth_ep, str) or not isinstance(token_ep, str):
            raise McpAuthError(
                f"Authorization server metadata at {url} lacks authorization_endpoint or token_endpoint."
            )
        # The user's credentials are typed into the authorization endpoint, so it must not be plain http off loopback.
        _require_safe_url(auth_ep, "Authorization endpoint")
        # RFC 8414 section 3.3: the issuer is required and must match exactly the one the metadata was asked for (no
        # trailing-slash normalisation). The redirect's `iss` is checked against this value, so a looser check here
        # would let another issuer pass that check.
        declared_issuer: object = meta.get("issuer")
        if not isinstance(declared_issuer, str):
            raise McpAuthError(f"Authorization server metadata at {url} has no issuer; RFC 8414 requires one.")
        if declared_issuer != issuer:
            raise McpAuthError(
                f"Authorization server metadata at {url} names issuer {declared_issuer!r}, not {issuer!r}."
            )
        return AuthorizationServer(
            issuer=issuer,
            authorization_endpoint=auth_ep,
            token_endpoint=token_ep,
            code_challenge_methods=_strings(meta.get("code_challenge_methods_supported")),
            iss_parameter_supported=meta.get("authorization_response_iss_parameter_supported") is True,
            token_endpoint_auth_methods=_strings(meta.get("token_endpoint_auth_methods_supported")),
            registration_endpoint=meta["registration_endpoint"]
            if isinstance(meta.get("registration_endpoint"), str)
            else None,
            client_id_metadata_document_supported=meta.get("client_id_metadata_document_supported") is True,
        )
    if legacy_defaults:
        # 2025-03-26 (section 2.3): with no metadata, the endpoints sit at fixed paths under the server's origin.
        return AuthorizationServer(
            issuer=issuer,
            authorization_endpoint=f"{issuer.rstrip('/')}/authorize",
            token_endpoint=f"{issuer.rstrip('/')}/token",
            code_challenge_methods=("S256",),
            iss_parameter_supported=False,
            token_endpoint_auth_methods=(),
            registration_endpoint=f"{issuer.rstrip('/')}/register",
        )
    raise _NoAuthServerMetadata(f"No authorization server metadata found for issuer {issuer}.")


def _register_client(endpoint: str, redirect_uri: str, client_name: str, timeout: float) -> ClientRegistration:
    """RFC 7591 dynamic registration as a public client: PKCE instead of a secret, one redirect URI."""
    _require_safe_url(endpoint, "Registration endpoint")
    body = json.dumps(
        {
            "client_name": client_name,
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
    ).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - scheme checked above
        endpoint,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw: object = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise McpAuthError(f"Client registration at {endpoint} answered HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise McpAuthError(f"Client registration at {endpoint} failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise McpAuthError(f"Client registration at {endpoint} did not return JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise McpAuthError(f"Client registration at {endpoint} did not return a JSON object.")
    reply = cast(dict[str, Any], raw)
    client_id = reply.get("client_id")
    if not isinstance(client_id, str) or not client_id:
        raise McpAuthError(f"Client registration at {endpoint} returned no client_id.")
    # We asked for a public client (token_endpoint_auth_method none), so any secret the server returns is ignored.
    # Real servers do send one anyway, with no method echoed, and the authorization server then advertises no secret
    # method we can use; a token request with that secret would fail for every sign-in.
    return ClientRegistration(client_id=client_id, client_secret=None)


def pkce_pair() -> tuple[str, str]:
    """A PKCE (RFC 7636) verifier and its S256 challenge. The verifier is 64 unreserved characters."""
    verifier = "".join(secrets.choice(_PKCE_ALPHABET) for _ in range(64))
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


class OAuthClient:
    """Signs an MCP client in and keeps its access token fresh. Public client only: no client secret, PKCE always.

    `client_id` is the one the authorization server knows (registered by hand for now). `resource` defaults to the MCP
    URL, because the spec requires the resource indicator to be exactly the URL the protected resource publishes.
    """

    def __init__(
        self,
        mcp_url: str,
        *,
        client_id: str | None = None,
        redirect_uri: str,
        redirect_handler: RedirectHandler,
        store: TokenStore,
        scope: str | None = None,
        timeout: float = 30.0,
        client_secret: str | None = None,
        client_name: str = "strata-python",
        client_metadata_url: str | None = None,
    ) -> None:
        if not mcp_url.startswith(("http://", "https://")) or not redirect_uri:
            raise McpAuthError("OAuthClient needs an http(s) MCP URL and a redirect URI.")
        if client_secret is not None and client_id is None:
            raise McpAuthError(
                "client_secret needs a client_id; a registered client gets its secret from registration."
            )
        self.mcp_url = mcp_url
        # None means dynamic registration (RFC 7591): the client ID is requested once and kept in the store.
        self.client_id = client_id
        # None is a public client (PKCE only). A secret is sent the way the server advertises it, see _client_auth.
        self.client_secret = client_secret
        self.client_name = client_name
        if client_metadata_url is not None:
            _require_safe_url(client_metadata_url, "Client ID metadata URL")
        # The https URL at which this client's metadata document is served, used as the client ID where the server
        # supports client ID metadata documents. The document must name this exact URL as its client_id.
        self.client_metadata_url = client_metadata_url
        self.redirect_uri = redirect_uri
        self.redirect_handler = redirect_handler
        self.store = store
        self.scope = scope
        self.timeout = float(timeout)
        self._resource: ProtectedResource | None = None
        self._server: AuthorizationServer | None = None
        # True when the server published no protected resource metadata (2025-03-26): it is its own authorization server.
        self._legacy = False
        # Threads in one process take turns, and processes that share the token file take turns too (the file lock).
        # Without this, two refreshes of one rotating refresh token race: the loser's `invalid_grant` would clear the
        # winner's fresh tokens.
        self._thread_lock = threading.RLock()

    @contextmanager
    def _exclusive(self) -> Generator[None]:
        with self._thread_lock:
            self.store.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.store.path.with_name(self.store.path.name + ".lock")
            with open(lock_path, "a+b") as fh, oslib.file_lock(fh):
                yield

    def _client(self, server: AuthorizationServer | None) -> ClientRegistration:
        """The client ID to use: the configured one, else a stored registration for this issuer and redirect URI, else
        a new registration. A stored registration for another issuer or redirect URI is not reused: its ID would be
        sent where the server does not know it."""
        if self.client_id is not None:
            return ClientRegistration(self.client_id, self.client_secret)
        if self.client_metadata_url is not None and server is not None and server.client_id_metadata_document_supported:
            return ClientRegistration(
                self.client_metadata_url, None, issuer=server.issuer, redirect_uri=self.redirect_uri
            )
        stored = self.store.load_registration()
        if (
            stored is not None
            and server is not None
            and stored.issuer == server.issuer
            and stored.redirect_uri == self.redirect_uri
        ):
            return stored
        if server is None or server.registration_endpoint is None:
            raise McpAuthError(
                "No client_id is configured and the authorization server has no registration endpoint (RFC 7591)."
            )
        registered = _register_client(server.registration_endpoint, self.redirect_uri, self.client_name, self.timeout)
        bound = ClientRegistration(
            client_id=registered.client_id,
            client_secret=registered.client_secret,
            issuer=server.issuer,
            redirect_uri=self.redirect_uri,
        )
        self.store.save_registration(bound)
        return bound

    def _load_tokens(self) -> OAuthTokens | None:
        """The stored tokens, or None. A corrupt file is cleared: a damaged cache must not block the next sign-in."""
        try:
            return self.store.load()
        except McpAuthError:
            self.store.clear()
            return None

    def peek_access_token(self) -> str | None:
        """The stored token if it is fresh now, else None. Never signs in: the caller sends the request without it."""
        with self._exclusive():
            tokens = self._load_tokens()
            if tokens is not None and tokens.is_fresh(time.time()):
                return tokens.access_token
            return None

    def access_token(self) -> str:
        """A token that is fresh now: the stored one, refreshed if it has expired, or a new sign-in if neither works."""
        with self._exclusive():
            # Read under the lock: another process may have refreshed while this one waited, and its tokens are the
            # ones to use.
            tokens = self._load_tokens()
            if tokens is not None and tokens.is_fresh(time.time()):
                return tokens.access_token
            if tokens is not None and tokens.refresh_token:
                try:
                    return self._refresh(tokens).access_token
                except McpTokenRejected as exc:
                    if exc.error != "invalid_grant":
                        raise  # a transient or client problem: the refresh token may still be good
                    # The refresh token itself was refused: it is as good as none, so sign in again. The stored
                    # tokens stay until a sign-in succeeds and overwrites them, so a failed sign-in loses nothing.
            return self._sign_in().access_token

    def renew_access_token(self) -> str | None:
        """The stored token if fresh, else the stored token refreshed with its refresh token. Never signs in: with no
        usable token it returns None, and the caller decides what to do. Used where a request cannot wait for a 401."""
        with self._exclusive():
            tokens = self._load_tokens()
            if tokens is None:
                return None
            if tokens.is_fresh(time.time()):
                return tokens.access_token
            if tokens.refresh_token:
                try:
                    return self._refresh(tokens).access_token
                except McpTokenRejected as exc:
                    if exc.error != "invalid_grant":
                        raise
            return None

    def handle_unauthorized(self, www_authenticate: str | None, *, insufficient_scope: bool = False) -> str:
        """The server answered 401: refresh the stored token if there is one, otherwise sign in again. Returns the
        access token now in hand, so the caller can retry with it: the new token may be too close to expiry for
        `peek_access_token` to accept it, and the retry must not drop it.

        The stored refresh token is used first. A token with no `expires_in` looks fresh forever, so a 401 is the only
        sign that it expired, and a full sign-in would then be needed for every expiry a refresh could cure. The stored
        tokens are not cleared up front: if the sign-in fails, the refresh token must still be there.
        """
        with self._exclusive():
            self._resource = None
            self._server = None
            if www_authenticate and not insufficient_scope:
                # Resolve the challenge's resource_metadata hint before any refresh, so the refresh is sent to the
                # authorization server the hint names, not one guessed from the resource URL.
                self._discover_resource(www_authenticate)
            tokens = self._load_tokens()
            # A refresh keeps the scope the token already has, so it cannot answer insufficient_scope: sign in instead.
            if not insufficient_scope and tokens is not None and tokens.refresh_token:
                try:
                    return self._refresh(tokens).access_token
                except McpTokenRejected as exc:
                    if exc.error != "invalid_grant":
                        raise
                    # Refused refresh token: sign in below. The stored tokens are not cleared first (see access_token).
            return self._sign_in(www_authenticate=www_authenticate).access_token

    def sign_in(self, *, www_authenticate: str | None = None) -> OAuthTokens:
        """The authorization code flow with PKCE, from discovery to stored tokens."""
        with self._exclusive():
            return self._sign_in(www_authenticate=www_authenticate)

    def _sign_in(self, *, www_authenticate: str | None = None) -> OAuthTokens:
        resource = self._discover_resource(www_authenticate)
        server = self._discover_server(resource)
        if "S256" not in server.code_challenge_methods:
            raise McpAuthError(
                f"Authorization server {server.issuer} does not advertise PKCE S256; the spec requires it."
            )
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(24)
        client = self._client(server)
        scope = self._scope_for(resource, www_authenticate)
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": client.client_id,
            "redirect_uri": self.redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "resource": resource.resource,
        }
        if scope:
            params["scope"] = scope
        auth_url = f"{server.authorization_endpoint}?{urllib.parse.urlencode(params)}"
        landed = self.redirect_handler(auth_url)
        code = self._code_from_redirect(landed, state=state, server=server)
        fields = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "client_id": client.client_id,
            "code_verifier": verifier,
            "resource": resource.resource,
        }
        fields, basic = self._client_auth(server, fields)
        tokens = self._token_response(server.token_endpoint, fields, basic=basic)
        tokens = replace(tokens, issuer=server.issuer)
        self.store.save(tokens)
        return tokens

    def _client_auth(
        self, server: AuthorizationServer, fields: dict[str, str]
    ) -> tuple[dict[str, str], tuple[str, str] | None]:
        """How this client authenticates at the token endpoint: nothing for a public client, else whichever secret
        method the server advertises (basic is the RFC 8414 default). Never both at once."""
        client = self._client(server)
        if client.client_secret is None:
            return fields, None
        methods = server.token_endpoint_auth_methods
        if not methods or "client_secret_basic" in methods:
            return fields, (client.client_id, client.client_secret)
        if "client_secret_post" in methods:
            return {**fields, "client_secret": client.client_secret}, None
        raise McpAuthError(
            f"Authorization server {server.issuer} advertises neither client_secret_basic nor client_secret_post."
        )

    def _scope_for(self, resource: ProtectedResource, www_authenticate: str | None) -> str | None:
        """The scope to ask for. The server's challenge is the most specific word, so it wins; then the caller's scope;
        then what the resource publishes. Nothing at all means no scope parameter, not an empty one."""
        challenged = scope_from_challenge(www_authenticate)
        if challenged:
            return challenged
        if self.scope:
            return self.scope
        if resource.scopes_supported:
            return " ".join(resource.scopes_supported)
        return None

    def _discover_resource(self, www_authenticate: str | None) -> ProtectedResource:
        if self._resource is None:
            try:
                self._resource = discover_protected_resource(
                    self.mcp_url, www_authenticate=www_authenticate, timeout=self.timeout
                )
                self._legacy = False
            except _NoResourceMetadata:
                # 2025-03-26 (section 2.3.1): with no resource metadata, the server's base URL is the authorization base.
                self._resource = ProtectedResource(
                    resource=self.mcp_url, authorization_servers=(_origin(self.mcp_url),), scopes_supported=()
                )
                self._legacy = True
        return self._resource

    def _discover_server(self, resource: ProtectedResource) -> AuthorizationServer:
        if self._server is None:
            # The first advertised server is the one the resource names as primary (RFC 9728 section 2).
            self._server = discover_authorization_server(
                resource.authorization_servers[0], timeout=self.timeout, legacy_defaults=self._legacy
            )
        return self._server

    def _code_from_redirect(self, landed: str, *, state: str, server: AuthorizationServer) -> str:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(landed).query)
        if "error" in query:
            desc = query.get("error_description", [""])[0]
            raise McpAuthError(f"Authorization refused: {query['error'][0]} {desc}".rstrip())
        if query.get("state", [None])[0] != state:
            raise McpAuthError("Authorization redirect state does not match the request: possibly a forged redirect.")
        # RFC 9207: when the server says it sends `iss`, the redirect must name the issuer that was discovered.
        iss = query.get("iss", [None])[0]
        if server.iss_parameter_supported and iss is None:
            raise McpAuthError("Authorization server advertises iss support but the redirect carried no iss.")
        if iss is not None and iss != server.issuer:
            raise McpAuthError(f"Authorization redirect iss {iss!r} is not the discovered issuer {server.issuer!r}.")
        code = query.get("code", [None])[0]
        if not code:
            raise McpAuthError("Authorization redirect carried no code.")
        return code

    def _refresh(self, stored: OAuthTokens) -> OAuthTokens:
        resource = self._discover_resource(None)
        server = self._discover_server(resource)
        # The refresh token goes only to the server that issued it. Discovery can land somewhere else (a 2025-03-26
        # resource server is its own authorization server, and a challenge may name a different one), and sending the
        # refresh token there would hand it to a server that did not issue it. A mismatch means sign in again.
        if stored.issuer is not None and stored.issuer != server.issuer:
            raise McpTokenRejected(
                f"Stored refresh token was issued by {stored.issuer}, not {server.issuer}: signing in again.",
                "invalid_grant",
            )
        fields = {
            "grant_type": "refresh_token",
            "refresh_token": stored.refresh_token or "",
            "client_id": self._client(server).client_id,
            "resource": resource.resource,
        }
        fields, basic = self._client_auth(server, fields)
        tokens = self._token_response(server.token_endpoint, fields, basic=basic)
        tokens = replace(tokens, issuer=server.issuer)
        self.store.save(tokens)
        return tokens

    def _token_response(
        self, token_endpoint: str, fields: dict[str, str], *, basic: tuple[str, str] | None = None
    ) -> OAuthTokens:
        body = _post_form(token_endpoint, fields, self.timeout, basic=basic)
        access = body.get("access_token")
        if not isinstance(access, str) or not access:
            raise McpAuthError("Token response carried no access_token.")
        expires_in = body.get("expires_in")
        expires_at = time.time() + float(expires_in) if isinstance(expires_in, (int, float)) else None
        refresh = body.get("refresh_token")
        scope = body.get("scope")
        return OAuthTokens(
            access_token=access,
            token_type=str(body.get("token_type") or "Bearer"),
            expires_at=expires_at,
            # A refresh response may omit the refresh token: the old one still stands.
            refresh_token=refresh if isinstance(refresh, str) else fields.get("refresh_token"),
            scope=scope if isinstance(scope, str) else None,
        )
