"""Static GTFS zips that arrive by upload or by URL: validate, store, register.

Both routes write the bytes to a temporary file in the uploads directory first. `finish` then
checks the archive listing (nothing is extracted), moves it to `<uploads>/<name>.zip` and
registers it as a `static` dataset through `DataService.register`, the code path of
`POST /api/datasets`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

from stoptimes.core.catalog.store import Catalog
from stoptimes.studio import fetch as fetcher
from stoptimes.studio.config import get_settings, uploads_dir
from stoptimes.studio.data_service import DataError, DataService
from stoptimes.studio.gtfs_zip import NotAGtfsZip, require_gtfs
from stoptimes.studio.schemas import DatasetRegister, DatasetSummary


def _problem(field: str, message: str) -> list[dict[str, object]]:
    return [{"loc": ["body", field], "msg": message, "type": "value_error"}]


def check_free(name: str, overwrite: bool) -> None:
    """Refuse early, before reading any bytes, when `name` exists and may not be replaced."""
    try:
        existing = Catalog().get(name)
    except (OSError, ValueError) as exc:
        raise DataError(500, f"the data catalog cannot be read: {exc}") from exc
    if existing is not None and not overwrite:
        raise DataError(409, f"dataset {name!r} already exists (pass overwrite to replace it)")


@contextlib.contextmanager
def temp_file() -> Iterator[tuple[Path, int]]:
    """A temporary `.part` file in the uploads directory, removed on exit if still there."""
    directory = uploads_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, raw = tempfile.mkstemp(dir=directory, prefix=".incoming-", suffix=".part")
    except OSError as exc:
        raise DataError(500, f"cannot write to the uploads directory: {exc.strerror}") from None
    path = Path(raw)
    try:
        yield path, fd
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
        path.unlink(missing_ok=True)


async def receive(chunks: AsyncIterator[bytes], path: Path, fd: int, limit: int) -> int:
    """Write the request body to `fd`, counting bytes; 413 past `limit` bytes."""
    size = 0
    with os.fdopen(os.dup(fd), "wb") as out:
        async for chunk in chunks:
            size += len(chunk)
            if size > limit:
                raise DataError(413, f"the upload is larger than the {limit // 2**20} MB limit")
            await asyncio.to_thread(out.write, chunk)
    if size == 0:
        raise DataError(422, "the request body is empty; send the zip as the raw body")
    return size


def download(url: str, path: Path) -> None:
    """Fetch `url` into `path` through the shared fetch module."""
    try:
        with path.open("wb") as sink:
            got = fetcher.fetch(url, sink)
    except fetcher.FetchError as exc:
        raise DataError(exc.status_code, exc.message) from None
    if not 200 <= got.status < 300:
        raise DataError(502, f"the server answered HTTP {got.status}; no zip was downloaded")


async def finish(
    service: DataService, *, name: str, source: str, temp: Path, overwrite: bool
) -> DatasetSummary:
    """Validate `temp`, move it to `<uploads>/<name>.zip` and register it."""
    try:
        with temp.open("rb") as handle:
            await asyncio.to_thread(require_gtfs, handle)
    except NotAGtfsZip as exc:
        raise DataError(422, _problem("file", str(exc))) from None
    final = uploads_dir() / f"{name}.zip"
    if final.parent != uploads_dir():
        raise DataError(422, _problem("name", "invalid dataset name"))
    replaced = final.exists()
    os.replace(temp, final)
    try:
        return await service.register(
            DatasetRegister(
                name=name, location=str(final), source=source, kind="static", overwrite=overwrite
            )
        )
    except BaseException:
        if not replaced:
            final.unlink(missing_ok=True)
        raise


def max_upload_bytes() -> int:
    return get_settings().max_upload_mb * 2**20
