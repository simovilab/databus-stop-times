"""The one place studio downloads from a user-supplied URL (feed check, static GTFS by URL).

`fetch(url, sink)` streams the body into `sink` and enforces, in this order of concern:

- only http and https, and no credentials inside the URL;
- a 10 s connect/read timeout and a total time limit;
- a size cap (`STUDIO_MAX_FETCH_MB`) counted while streaming, never after;
- no automatic redirects: every hop is followed here and checked like the first request;
- in hosted mode (tokens file set), every address the host resolves to must be a global one
  (no loopback, private, link-local, reserved), unless `STUDIO_ALLOW_PRIVATE_FETCH=1`. The
  request then connects to the address that was checked, so a second DNS answer cannot swap
  it. Local mode allows private addresses: people run feeds on localhost.

Error messages name the host at most. They never carry the URL (it can hold a key in its query
string), headers or any part of the response body.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from dataclasses import dataclass
from typing import BinaryIO
from urllib.parse import urljoin, urlsplit

import httpx
from stoptimes.studio.config import get_settings

TIMEOUT_S = 10.0
TOTAL_TIMEOUT_S = 300.0
MAX_REDIRECTS = 5
CHUNK = 64 * 1024
REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})

#: Tests set this to an `httpx.MockTransport`; production leaves it None (real network).
TRANSPORT: httpx.BaseTransport | None = None


class FetchError(RuntimeError):
    """A download that was refused or failed. `status_code` is what the API answers with."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class FetchResult:
    status: int
    content_type: str | None
    size: int  # bytes written to the sink
    host: str  # of the final request


def _resolve(host: str, port: int) -> list[str]:
    """Every address `host` resolves to. Tests replace this to stay off the network."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError):
        raise FetchError(502, f"cannot resolve the host {host!r}") from None
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def _is_global(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _split(url: str) -> tuple[str, str, int]:
    """(scheme, host, port) of a URL we are willing to request, else `FetchError(422)`."""
    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        raise FetchError(422, "the URL is not valid") from None
    if parts.scheme not in ("http", "https"):
        raise FetchError(422, "only http and https URLs can be fetched")
    if not host:
        raise FetchError(422, "the URL has no host")
    if parts.username or parts.password:
        raise FetchError(422, "the URL must not contain a user name or password")
    return parts.scheme, host, port or (443 if parts.scheme == "https" else 80)


def _pinned(url: str, host: str, port: int, address: str) -> tuple[str, dict[str, str], dict]:
    """Rewrite `url` to connect to `address`, keeping Host and TLS server name."""
    parts = urlsplit(url.strip())
    ip_host = f"[{address}]" if ":" in address else address
    netloc = f"{ip_host}:{port}" if parts.port else ip_host
    pinned = parts._replace(netloc=netloc).geturl()
    host_header = f"{host}:{parts.port}" if parts.port else host
    return pinned, {"Host": host_header}, {"sni_hostname": host}


def _prepare(url: str, restricted: bool) -> tuple[str, dict[str, str], dict, str]:
    scheme, host, port = _split(url)
    if not restricted:
        return url.strip(), {}, {}, host
    addresses = _resolve(host, port)
    if not addresses or not all(_is_global(a) for a in addresses):
        raise FetchError(
            422,
            f"the host {host!r} is not a public address; hosted studio only fetches public "
            "hosts (the operator can allow others with STUDIO_ALLOW_PRIVATE_FETCH=1)",
        )
    pinned, headers, extensions = _pinned(url, host, port, addresses[0])
    return pinned, headers, extensions, host


def _write_body(response: httpx.Response, sink: BinaryIO, limit: int, deadline: float) -> int:
    declared = response.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise FetchError(413, f"the download is larger than the {limit // 2**20} MB limit")
    size = 0
    for chunk in response.iter_bytes(CHUNK):
        size += len(chunk)
        if size > limit:
            raise FetchError(413, f"the download is larger than the {limit // 2**20} MB limit")
        if time.monotonic() > deadline:
            raise FetchError(504, "the download took too long")
        sink.write(chunk)
    return size


def fetch(
    url: str,
    sink: BinaryIO,
    *,
    max_bytes: int | None = None,
    allow_private: bool | None = None,
) -> FetchResult:
    """GET `url` into `sink`. Non-2xx answers are returned (status set), not raised.

    Raises `FetchError`: 422 for a refused URL, 413 past the size cap, 502/504 when the host
    cannot be reached or is too slow.
    """
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_fetch_mb * 2**20
    if allow_private is None:
        allow_private = (not settings.hosted) or settings.allow_private_fetch
    deadline = time.monotonic() + TOTAL_TIMEOUT_S
    current = url
    try:
        with httpx.Client(
            transport=TRANSPORT, follow_redirects=False, timeout=TIMEOUT_S, verify=True
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                target, headers, extensions, host = _prepare(current, not allow_private)
                with client.stream("GET", target, headers=headers, extensions=extensions) as resp:
                    location = resp.headers.get("location")
                    if resp.status_code in REDIRECT_CODES and location:
                        current = urljoin(current, location)
                        continue
                    sink.seek(0)
                    sink.truncate()
                    size = _write_body(resp, sink, limit, deadline)
                    return FetchResult(
                        status=resp.status_code,
                        content_type=resp.headers.get("content-type"),
                        size=size,
                        host=host,
                    )
            raise FetchError(502, f"more than {MAX_REDIRECTS} redirects")
    except FetchError:
        raise
    except httpx.TimeoutException:
        raise FetchError(504, f"the host {_safe_host(current)!r} timed out") from None
    except (httpx.HTTPError, OSError):
        raise FetchError(502, f"cannot reach the host {_safe_host(current)!r}") from None


def _safe_host(url: str) -> str:
    try:
        return urlsplit(url).hostname or "?"
    except ValueError:
        return "?"
