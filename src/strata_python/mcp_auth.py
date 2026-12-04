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
import hashlib
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

# Clock skew allowance: refresh a token this many seconds before it expires, so a request does not race the expiry.
_EXPIRY_SKEW_S = 30.0
_PKCE_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
_WWW_AUTH_RESOURCE_METADATA = re.compile(r'resource_metadata="([^"]+)"')


class McpAuthError(RuntimeError):
    """Sign-in or token handling failed: discovery found nothing, the redirect was wrong, or the server refused."""


@dataclass(frozen=True)
class OAuthTokens:
    access_token: str
    token_type: str
    expires_at: float | None
    refresh_token: str | None
    scope: str | None

    def is_fresh(self, now: float) -> bool:
        return self.expires_at is None or now < self.expires_at - _EXPIRY_SKEW_S

    def to_wire(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "token_type": self.token_type,
            "expires_at": self.expires_at,
            "refresh_token": self.refresh_token,
            "scope": self.scope,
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
        except (OSError, json.JSONDecodeError) as exc:
            raise McpAuthError(f"Token file {self.path} is unreadable: {exc}") from exc
        if not isinstance(raw, dict) or "access_token" not in raw:
            raise McpAuthError(f"Token file {self.path} has no access_token.")
        return OAuthTokens.from_wire(cast(dict[str, Any], raw))

    def save(self, tokens: OAuthTokens) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        # Created 600 from the start, so the secret is never readable by others, even for a moment. POSIX only: on
        # Windows the mode is advisory and the file rests on the user profile's ACL.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(tokens.to_wire(), fh)
        os.replace(tmp, self.path)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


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


RedirectHandler = Callable[[str], str]
"""Takes the authorization URL, sends the user through it, returns the URL the server redirected to."""


def _get_json(url: str, timeout: float) -> dict[str, Any] | None:
    """The JSON object at `url`, or None when it is missing (404). Other failures raise, since they mean a broken server."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")  # noqa: S310 - https or http only, checked by callers
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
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


def _post_form(url: str, fields: dict[str, str], timeout: float) -> dict[str, Any]:
    data = urllib.parse.urlencode(fields).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - https or http only, checked by callers
        url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise McpAuthError(f"POST {url} answered HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise McpAuthError(f"POST {url} failed: {exc}") from exc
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
        return ProtectedResource(
            resource=str(meta.get("resource") or mcp_url),
            authorization_servers=servers,
            scopes_supported=_strings(meta.get("scopes_supported")),
        )
    raise McpAuthError(f"No protected resource metadata found for {mcp_url}.")


def discover_authorization_server(issuer: str, *, timeout: float = 30.0) -> AuthorizationServer:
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
        return AuthorizationServer(
            issuer=str(meta.get("issuer") or issuer),
            authorization_endpoint=auth_ep,
            token_endpoint=token_ep,
            code_challenge_methods=_strings(meta.get("code_challenge_methods_supported")),
            iss_parameter_supported=meta.get("authorization_response_iss_parameter_supported") is True,
        )
    raise McpAuthError(f"No authorization server metadata found for issuer {issuer}.")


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
        client_id: str,
        redirect_uri: str,
        redirect_handler: RedirectHandler,
        store: TokenStore,
        scope: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not mcp_url.startswith(("http://", "https://")) or not redirect_uri:
            raise McpAuthError("OAuthClient needs an http(s) MCP URL and a redirect URI.")
        self.mcp_url = mcp_url
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.redirect_handler = redirect_handler
        self.store = store
        self.scope = scope
        self.timeout = float(timeout)
        self._resource: ProtectedResource | None = None
        self._server: AuthorizationServer | None = None

    def access_token(self) -> str:
        """A token that is fresh now: the stored one, refreshed if it has expired, or a new sign-in if neither works."""
        tokens = self.store.load()
        if tokens is not None and tokens.is_fresh(time.time()):
            return tokens.access_token
        if tokens is not None and tokens.refresh_token:
            try:
                return self._refresh(tokens.refresh_token).access_token
            except McpAuthError:
                # A refresh token the server no longer accepts is as good as none: sign in again.
                self.store.clear()
        return self.sign_in().access_token

    def handle_unauthorized(self, www_authenticate: str | None) -> None:
        """The server answered 401: the stored token is no use, so sign in again, starting from the 401's metadata hint."""
        self.store.clear()
        self._resource = None
        self._server = None
        self.sign_in(www_authenticate=www_authenticate)

    def sign_in(self, *, www_authenticate: str | None = None) -> OAuthTokens:
        """The authorization code flow with PKCE, from discovery to stored tokens."""
        resource = self._discover_resource(www_authenticate)
        server = self._discover_server(resource)
        if "S256" not in server.code_challenge_methods:
            raise McpAuthError(
                f"Authorization server {server.issuer} does not advertise PKCE S256; the spec requires it."
            )
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(24)
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "resource": resource.resource,
        }
        if self.scope:
            params["scope"] = self.scope
        auth_url = f"{server.authorization_endpoint}?{urllib.parse.urlencode(params)}"
        landed = self.redirect_handler(auth_url)
        code = self._code_from_redirect(landed, state=state, server=server)
        fields = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "client_id": self.client_id,
            "code_verifier": verifier,
            "resource": resource.resource,
        }
        tokens = self._token_response(server.token_endpoint, fields)
        self.store.save(tokens)
        return tokens

    def _discover_resource(self, www_authenticate: str | None) -> ProtectedResource:
        if self._resource is None:
            self._resource = discover_protected_resource(
                self.mcp_url, www_authenticate=www_authenticate, timeout=self.timeout
            )
        return self._resource

    def _discover_server(self, resource: ProtectedResource) -> AuthorizationServer:
        if self._server is None:
            # The first advertised server is the one the resource names as primary (RFC 9728 section 2).
            self._server = discover_authorization_server(resource.authorization_servers[0], timeout=self.timeout)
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

    def _refresh(self, refresh_token: str) -> OAuthTokens:
        resource = self._discover_resource(None)
        server = self._discover_server(resource)
        fields = {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": self.client_id,
            "resource": resource.resource,
        }
        tokens = self._token_response(server.token_endpoint, fields)
        self.store.save(tokens)
        return tokens

    def _token_response(self, token_endpoint: str, fields: dict[str, str]) -> OAuthTokens:
        body = _post_form(token_endpoint, fields, self.timeout)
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
