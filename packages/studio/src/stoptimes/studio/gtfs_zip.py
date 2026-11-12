"""Look inside a static GTFS zip without extracting it: tables present, required ones missing.

Only the archive listing is read. Absurd archives (too many members, huge declared sizes) are
refused. The table names and the required set are core's (`readers`, `contracts.data`).
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from typing import BinaryIO

from stoptimes.core.contracts.data import REQUIRED_STATIC_TABLES
from stoptimes.core.readers import _STATIC_TABLE_FILES

MAX_MEMBERS = 1000
MAX_DECLARED_BYTES = 20 * 2**30  # sum of the uncompressed sizes the listing claims


class NotAGtfsZip(ValueError):
    """The archive is not a zip, is absurd, or lacks required GTFS tables."""


@dataclass(frozen=True)
class ZipListing:
    tables: list[str]
    missing_required: list[str]
    members: int
    declared_bytes: int


def inspect_zip(source: BinaryIO) -> ZipListing:
    """The listing of `source`. Raises `NotAGtfsZip` if it is not a readable, sane zip."""
    try:
        with zipfile.ZipFile(source) as zf:
            infos = zf.infolist()
    except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError):
        raise NotAGtfsZip("the file is not a valid zip archive") from None
    if len(infos) > MAX_MEMBERS:
        raise NotAGtfsZip(f"the archive has {len(infos)} files; at most {MAX_MEMBERS} are allowed")
    declared = sum(i.file_size for i in infos)
    if declared > MAX_DECLARED_BYTES:
        raise NotAGtfsZip("the archive declares an unreasonably large uncompressed size")
    names = {i.filename for i in infos}
    tables = [table for table, filename in _STATIC_TABLE_FILES if filename in names]
    missing = [t for t in REQUIRED_STATIC_TABLES if t not in tables]
    return ZipListing(
        tables=tables, missing_required=missing, members=len(infos), declared_bytes=declared
    )


def require_gtfs(source: BinaryIO) -> ZipListing:
    """Like `inspect_zip`, but also refuses an archive that misses a required table."""
    listing = inspect_zip(source)
    if listing.missing_required:
        raise NotAGtfsZip(
            "the zip is missing required GTFS table(s): "
            + ", ".join(f"{t}.txt" for t in listing.missing_required)
        )
    return listing
