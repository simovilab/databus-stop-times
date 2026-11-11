"""`val.replay`: config of dataset names -> `stoptimes val replay` argv."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, JobConfigError
from stoptimes.studio.jobs.val_replay import build_val_replay

DATASETS = {
    "vp": DatasetEntry(
        name="vp", kind=DatasetKind.OBSERVATIONS, location="/data/vp", added_at=datetime.now(UTC)
    ),
    "tu": DatasetEntry(
        name="tu", kind=DatasetKind.OBSERVATIONS, location="s3://b/tu", added_at=datetime.now(UTC)
    ),
    "zip": DatasetEntry(
        name="zip", kind=DatasetKind.STATIC, location="/data/gtfs.zip", added_at=datetime.now(UTC)
    ),
    "dir": DatasetEntry(
        name="dir", kind=DatasetKind.STATIC, location="/data/gtfs", added_at=datetime.now(UTC)
    ),
}


@pytest.fixture
def ctx(tmp_path: Path) -> BuildContext:
    return BuildContext(job_dir=tmp_path / "job1", dataset_lookup=DATASETS.get)


def test_minimal_config(ctx: BuildContext) -> None:
    built = build_val_replay({"source": "bucr", "archive": "vp", "gtfs": "zip"}, ctx)
    assert built.argv == [
        *CLI_PREFIX, "val", "replay", "--source", "bucr", "--archive", "/data/vp",
        "--gtfs", "/data/gtfs.zip", "--out", str(ctx.job_dir / "scores.parquet"),
    ]  # fmt: skip
    assert built.config == {"source": "bucr", "archive": "vp", "gtfs": "zip"}


def test_full_config(ctx: BuildContext) -> None:
    built = build_val_replay(
        {
            "source": "mbta", "archive": "vp", "gtfs": "dir", "archive_tu": "tu",
            "start": "2026-11-01", "end": "2026-11-02T12:00:00+00:00",
            "routes": ["1", "39"], "predictors": ["baseline:schedule", "mlflow:m@staging"],
            "seed": 7, "track": False,
        },
        ctx,
    )  # fmt: skip
    tail = built.argv[len(CLI_PREFIX) + 2 :]
    assert tail[tail.index("--gtfs-dir") + 1] == "/data/gtfs"
    assert tail[tail.index("--archive-tu") + 1] == "s3://b/tu"
    assert tail.count("--route") == 2 and tail.count("--predictor") == 2
    assert tail[tail.index("--from") + 1] == "2026-11-01"
    assert tail[tail.index("--seed") + 1] == "7"
    assert tail[tail.index("--track") + 1] == ""


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"source": "b", "archive": "vp", "gtfs": "zip", "out": "/x"}, "extra_forbidden"),
        ({"source": "b", "archive": "vp"}, "missing"),
        ({"source": "../b", "archive": "vp", "gtfs": "zip"}, "string_pattern_mismatch"),
        ({"source": "b", "archive": "/etc", "gtfs": "zip"}, "string_pattern_mismatch"),
        ({"source": "b", "archive": "vp", "gtfs": "zip", "start": "soon"}, "ISO 8601"),
        ({"source": "b", "archive": "vp", "gtfs": "zip", "routes": ["--x"]}, "invalid route"),
        ({"source": "b", "archive": "nope", "gtfs": "zip"}, "no registered dataset"),
        ({"source": "b", "archive": "zip", "gtfs": "zip"}, "expected observations"),
        ({"source": "b", "archive": "vp", "gtfs": "vp"}, "expected static"),
    ],
)
def test_rejected_configs(ctx: BuildContext, config: dict, match: str) -> None:
    with pytest.raises(JobConfigError) as info:
        build_val_replay(config, ctx)
    assert match in str(info.value.detail)
