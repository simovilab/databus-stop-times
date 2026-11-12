"""`record.compact`: build `stoptimes record compact …` (the archive compaction).

A long-running job that writes the curated archive. Only the options a user needs are
exposed; the S3 endpoint stays the server's own (`mc` alias or environment).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from stoptimes.studio.jobs.data_common import field_errors, parse_config
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand, JobConfigError
from stoptimes.studio.schemas import RecordCompactConfig


def _iso_date(field: str, value: str | None) -> None:
    if value is None:
        return
    try:
        date.fromisoformat(value)
    except ValueError:
        raise JobConfigError(field_errors(field, "expected an ISO date, YYYY-MM-DD")) from None


def build_record_compact(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    cfg = parse_config(RecordCompactConfig, config)
    _iso_date("since", cfg.since)
    _iso_date("until", cfg.until)
    if cfg.since and cfg.until and cfg.until < cfg.since:
        raise JobConfigError(field_errors("until", "is before since"))
    argv = [*CLI_PREFIX, "record", "compact"]
    for feed in cfg.feeds:
        argv += ["--feed", feed]
    for flag, value in (
        ("--since", cfg.since),
        ("--until", cfg.until),
        ("--alias", cfg.alias),
        ("--bucket", cfg.bucket),
        ("--workers", cfg.workers),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if cfg.dry_run:
        argv.append("--dry-run")
    if cfg.force:
        argv.append("--force")
    return BuiltCommand(argv=argv, config=cfg.model_dump(mode="json", exclude_defaults=True))
