"""Access control (docs/UI_DESIGN.md §5): the tokens file and the one layer that enforces it.

Local mode (no `STUDIO_TOKENS_FILE`): every caller is the local operator. Token mode: every
`/api/**` request needs `Authorization: Bearer <token>`; anything but GET/HEAD/OPTIONS also
needs the operator role. WebSockets offer `[WS_BEARER_SUBPROTOCOL, <token>]` (browsers cannot
set headers) or send the header. Static web files and the SPA fallback stay public.

Enforcement is `AuthMiddleware`, a pure ASGI middleware around the whole app, so a new route
(studio's or a mounted val route) cannot opt out by forgetting a dependency. Routes read the
caller with `user_from_scope`. Tokens are never logged and never travel in a URL.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import stat
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stoptimes.studio.schemas import TOKEN_PATTERN, WS_BEARER_SUBPROTOCOL, AuthMode, Me, Role

logger = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

#: Where the middleware leaves the caller for the routes (`user_from_scope`).
USER_SCOPE_KEY = "studio.user"
LOCAL_USER = Me(name="local", role=Role.OPERATOR, auth=AuthMode.LOCAL)
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
WS_UNAUTHORIZED = 4401
_TOKEN_RE = re.compile(TOKEN_PATTERN)


class TokensFileError(ValueError):
    """The tokens file cannot be used. Messages name the line, never the token."""


@dataclass(frozen=True)
class TokenTable:
    """Callers by the sha256 digest of their token.

    Tokens are hashed at load and looked up by digest rather than compared with
    `hmac.compare_digest` over every entry: a dict lookup's timing can at most leak bits of
    the *digest* of a guess, which says nothing useful about any real token, and the lookup
    stays O(1). Only digests are kept in memory after loading.
    """

    by_digest: Mapping[str, Me]

    def lookup(self, token: str | None) -> Me | None:
        if not token or not _TOKEN_RE.match(token):
            return None
        return self.by_digest.get(_digest(token))


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _parse_line(line: str, number: int) -> tuple[str, Me] | None:
    """`token role name…` → (digest, caller); None for blank and comment lines."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split(None, 2)
    if len(parts) < 3:
        raise TokensFileError(f"line {number}: expected 'token role name'")
    token, role, name = parts
    if not _TOKEN_RE.match(token):
        raise TokensFileError(
            f"line {number}: the token must be 24-128 URL-safe characters ([A-Za-z0-9_-])"
        )
    if role not in {r.value for r in Role}:
        raise TokensFileError(f"line {number}: role must be viewer or operator, got {role!r}")
    return _digest(token), Me(name=name.strip(), role=Role(role), auth=AuthMode.TOKEN)


def _warn_if_shared(path: Path) -> None:
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        logger.warning(
            "studio tokens file %s is accessible by group or others (mode %o); run chmod 600 on it",
            path,
            stat.S_IMODE(mode),
        )


def load_tokens(path: Path) -> TokenTable:
    """Read `path`; raise `TokensFileError` on any malformed or duplicate line."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TokensFileError(f"cannot read tokens file {path}: {exc.strerror}") from None
    _warn_if_shared(path)
    table: dict[str, Me] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        parsed = _parse_line(line, number)
        if parsed is None:
            continue
        digest, user = parsed
        if digest in table:
            raise TokensFileError(f"line {number}: duplicate token (already used earlier)")
        table[digest] = user
    if not table:
        raise TokensFileError(f"tokens file {path} holds no tokens")
    return TokenTable(by_digest=table)


def user_from_scope(scope: Mapping[str, Any]) -> Me | None:
    """The caller `AuthMiddleware` authenticated for this request, if any."""
    user = scope.get(USER_SCOPE_KEY)
    return user if isinstance(user, Me) else None


# ---------------------------------------------------------------------------
# The middleware
# ---------------------------------------------------------------------------


#: The interactive API docs describe every route, so they are guarded like the API itself.
_GUARDED_EXACT = frozenset({"/api", "/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})


def _is_api(path: str) -> bool:
    return path in _GUARDED_EXACT or path.startswith("/api/")


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _bearer(scope: Scope) -> str | None:
    raw = _header(scope, b"authorization")
    if raw is None:
        return None
    scheme, _, token = raw.strip().partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


def _offered_subprotocols(scope: Scope) -> list[str]:
    return [p.strip() for p in scope.get("subprotocols", []) if p]


def _ws_token(scope: Scope) -> str | None:
    """The token from `[WS_BEARER_SUBPROTOCOL, <token>]`, else from the Authorization header."""
    offered = _offered_subprotocols(scope)
    if WS_BEARER_SUBPROTOCOL in offered:
        rest = [p for p in offered if p != WS_BEARER_SUBPROTOCOL]
        if rest:
            return rest[0]
    return _bearer(scope)


async def _send_json(
    send: Send, status: int, detail: str, headers: list[tuple[bytes, bytes]]
) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _with_marker_subprotocol(scope: Scope, send: Send) -> Send:
    """Accept with `WS_BEARER_SUBPROTOCOL` (never the token) when the client offered it."""
    if WS_BEARER_SUBPROTOCOL not in _offered_subprotocols(scope):
        return send

    async def wrapped(message: Message) -> None:
        if message.get("type") == "websocket.accept":
            message = {**message, "subprotocol": WS_BEARER_SUBPROTOCOL}
        await send(message)

    return wrapped


class AuthMiddleware:
    """Authenticate every `/api/**` HTTP request and WebSocket (see the module docstring)."""

    def __init__(self, app: ASGIApp, tokens: TokenTable | None = None) -> None:
        self.app = app
        self.tokens = tokens

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        if kind not in ("http", "websocket") or not _is_api(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await self._websocket(scope, receive, send)
        else:
            await self._http(scope, receive, send)

    async def _http(self, scope: Scope, receive: Receive, send: Send) -> None:
        method = scope.get("method", "GET").upper()
        if self.tokens is None:
            await self.app({**scope, USER_SCOPE_KEY: LOCAL_USER}, receive, send)
            return
        if method == "OPTIONS":  # CORS preflight carries no credentials
            await self.app(scope, receive, send)
            return
        user = self.tokens.lookup(_bearer(scope))
        if user is None:
            challenge = [(b"www-authenticate", b"Bearer")]
            await _send_json(send, 401, "a valid bearer token is required", challenge)
            return
        if method not in SAFE_METHODS and user.role is not Role.OPERATOR:
            await _send_json(send, 403, "this action needs the operator role", [])
            return
        await self.app({**scope, USER_SCOPE_KEY: user}, receive, send)

    async def _websocket(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.tokens is None:
            user: Me | None = LOCAL_USER
        else:
            user = self.tokens.lookup(_ws_token(scope))
        if user is None:
            await receive()  # websocket.connect
            await send(
                {"type": "websocket.close", "code": WS_UNAUTHORIZED, "reason": "unauthorized"}
            )
            return
        await self.app(
            {**scope, USER_SCOPE_KEY: user}, receive, _with_marker_subprotocol(scope, send)
        )
