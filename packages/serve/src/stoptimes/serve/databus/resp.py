"""A minimal, stdlib-only Redis client (RESP2) with the handful of commands the engine needs.

Why not ``redis-py``: the serving stack must not grow a dependency for five commands, and the
workspace lock is not ours to change (PLAN §10). The surface mirrors ``redis.Redis`` with
``decode_responses=True`` -- ``get``, ``set(..., ex=)``, ``smembers``, ``hgetall``, ``ping`` --
so a ``redis.Redis`` instance (or a test fake) can be passed wherever a :class:`RespClient` is.

One socket, reconnect on failure; not thread-safe (the engine is single-threaded).
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import unquote, urlparse


class RedisError(RuntimeError):
    """A Redis error reply, or a connection/protocol failure."""


class RedisLike(Protocol):
    """What the engine needs from a Redis client (``redis.Redis(decode_responses=True)`` fits)."""

    def get(self, name: str) -> str | None: ...

    def set(self, name: str, value: str, ex: int | None = None) -> Any: ...

    def smembers(self, name: str) -> set[str]: ...

    def hgetall(self, name: str) -> dict[str, str]: ...


@dataclass(frozen=True)
class RedisAddress:
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str | None = None
    username: str | None = None

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> RedisAddress:
        """``REDIS_URL`` (``redis://[user:pass@]host:port/db``) wins; else databus's ``REDIS_HOST`` /
        ``REDIS_PORT`` / ``REDIS_PASSWORD`` / ``REDIS_DB``."""
        env = os.environ if environ is None else environ
        url = (env.get("REDIS_URL") or "").strip()
        if url:
            return cls.from_url(url)
        return cls(
            host=env.get("REDIS_HOST") or "localhost",
            port=int(env.get("REDIS_PORT") or 6379),
            db=int(env.get("REDIS_DB") or 0),
            password=env.get("REDIS_PASSWORD") or None,
        )

    @classmethod
    def from_url(cls, url: str) -> RedisAddress:
        parsed = urlparse(url)
        if parsed.scheme != "redis":
            raise ValueError(f"unsupported Redis URL scheme {parsed.scheme!r} (expected redis://)")
        db = parsed.path.lstrip("/")
        return cls(
            host=parsed.hostname or "localhost",
            port=parsed.port or 6379,
            db=int(db) if db else 0,
            password=unquote(parsed.password) if parsed.password else None,
            username=unquote(parsed.username) if parsed.username else None,
        )

    def __repr__(self) -> str:  # never print the password
        return f"RedisAddress(host={self.host!r}, port={self.port}, db={self.db}, auth={'yes' if self.password else 'no'})"


def _encode(*args: Any) -> bytes:
    out = [b"*%d\r\n" % len(args)]
    for arg in args:
        data = arg if isinstance(arg, bytes) else str(arg).encode()
        out.append(b"$%d\r\n%s\r\n" % (len(data), data))
    return b"".join(out)


class RespClient:
    """See the module docstring."""

    def __init__(self, address: RedisAddress, *, timeout_s: float = 5.0) -> None:
        self.address = address
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None
        self._buf = b""

    # -- connection ------------------------------------------------------------------

    def _connect(self) -> None:
        sock = socket.create_connection((self.address.host, self.address.port), timeout=self.timeout_s)
        self._sock, self._buf = sock, b""
        try:
            if self.address.password:
                self._auth()
            if self.address.db:
                self._roundtrip("SELECT", self.address.db)
        except Exception:
            self.close()
            raise

    def _auth(self) -> None:
        args = ("AUTH", self.address.username, self.address.password) if self.address.username else ("AUTH", self.address.password)
        try:
            self._roundtrip(*args)
        except RedisError as exc:
            # databus dev runs `state` without --requirepass while .env still sets REDIS_PASSWORD:
            # a server with no password configured is not an authentication failure.
            if "without any password configured" not in str(exc) and "no password is set" not in str(exc):
                raise

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock, self._buf = None, b""

    def execute(self, *args: Any) -> Any:
        """Send one command; one reconnect attempt on a broken connection (not on an error reply)."""
        for attempt in (0, 1):
            if self._sock is None:
                try:
                    self._connect()
                except OSError as exc:
                    raise RedisError(f"cannot connect to {self.address!r}: {exc}") from exc
            try:
                return self._roundtrip(*args)
            except (OSError, ConnectionError) as exc:
                self.close()
                if attempt:
                    raise RedisError(f"connection to {self.address!r} failed: {exc}") from exc
        raise AssertionError("unreachable")

    def _roundtrip(self, *args: Any) -> Any:
        assert self._sock is not None
        self._sock.sendall(_encode(*args))
        return self._read_reply()

    # -- RESP2 parsing -----------------------------------------------------------------

    def _readline(self) -> bytes:
        while b"\r\n" not in self._buf:
            self._fill()
        line, _, self._buf = self._buf.partition(b"\r\n")
        return line

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n + 2:
            self._fill()
        data, self._buf = self._buf[:n], self._buf[n + 2 :]
        return data

    def _fill(self) -> None:
        assert self._sock is not None
        chunk = self._sock.recv(65536)
        if not chunk:
            raise ConnectionError("connection closed by server")
        self._buf += chunk

    def _read_reply(self) -> Any:
        line = self._readline()
        kind, rest = line[:1], line[1:]
        if kind == b"+":
            return rest.decode()
        if kind == b"-":
            raise RedisError(rest.decode())
        if kind == b":":
            return int(rest)
        if kind == b"$":
            n = int(rest)
            return None if n < 0 else self._read_exact(n).decode()
        if kind == b"*":
            n = int(rest)
            return None if n < 0 else [self._read_reply() for _ in range(n)]
        raise RedisError(f"unexpected RESP reply {line[:40]!r}")

    # -- commands (redis-py names and return shapes, decode_responses=True) ----------

    def ping(self) -> bool:
        return self.execute("PING") == "PONG"

    def get(self, name: str) -> str | None:
        return self.execute("GET", name)

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        args: tuple[Any, ...] = ("SET", name, value)
        if ex is not None:
            args += ("EX", int(ex))
        return self.execute(*args) == "OK"

    def smembers(self, name: str) -> set[str]:
        return set(self.execute("SMEMBERS", name) or [])

    def hgetall(self, name: str) -> dict[str, str]:
        flat = self.execute("HGETALL", name) or []
        return dict(zip(flat[::2], flat[1::2]))
