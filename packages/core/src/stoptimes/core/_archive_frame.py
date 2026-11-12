"""Vectorized raw-archive -> Observation frame conversion.

The column-wise equivalent of mapping every row through
`contracts.adapters.observation_from_vp_row` / `observation_from_tu_row` and
dumping the `Observation`s back into a frame — without building one pydantic
object per row (impractical beyond ~1e5 rows). The adapters stay the
row-level reference; `tests/test_readers_archive_vectorized.py` pins the two
paths to the same output.

Null handling: NaN / None / `pd.NA` in a string column all become `None`.
Row-path rejections are kept deliberately: a missing *required* column, or a
null `trip_id` (both kinds) / `stop_id` / `stop_sequence` (trip updates), raises
`ValueError` with a count and the first offending row, exactly the cases where
`Observation` validation fails. A null `ts` is allowed (as in the row path:
`Observation.ts` is optional). A null `lat`/`lon` stays NaN (the row path's
`float(nan)` is accepted too).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from stoptimes.core.contracts.data import (
    OBSERVATION_TU_SCHEMA,
    OBSERVATION_VP_SCHEMA,
    UTC_DTYPE,
    ObservationKind,
    TableSchema,
    coerce_utc_ns,
)

_VP_REQUIRED = ("ts", "lat", "lon", "trip_id")
_TU_REQUIRED = ("ts", "trip_id", "stop_id", "stop_sequence")
_VP_NON_NULL = ("trip_id",)
_TU_NON_NULL = ("trip_id", "stop_id", "stop_sequence")
# Archive column that feeds an Observation column when the names differ.
_TU_RENAMES = {"schedule_relationship": "stu_schedule_relationship"}


def _source_column(raw: pd.DataFrame, name: str) -> pd.Series:
    if name in raw.columns:
        return raw[name]
    return pd.Series([None] * len(raw), index=raw.index, dtype=object)


def _as_str(series: pd.Series) -> pd.Series:
    """String column with missing values as the pandas default (NaN-backed `str`).

    An all-missing column stays object/None, as a frame built from row dicts has it.
    """
    obj = series.astype(object).where(series.notna(), None)
    if obj.isna().all():
        return obj
    return obj.astype("str")


def _as_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="raise").astype("float64")


def _as_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="raise").astype("Int64")


def _as_ts(series: pd.Series) -> pd.Series:
    return coerce_utc_ns(pd.to_datetime(series, utc=True))


def _as_bool(series: pd.Series) -> pd.Series:
    nullable = series.astype("boolean")
    if nullable.isna().any():
        return nullable.astype(object).where(nullable.notna(), None)
    return nullable.astype(bool)


def _convert(series: pd.Series, dtype: str) -> pd.Series:
    if dtype == UTC_DTYPE:
        return _as_ts(series)
    if dtype == "float64":
        return _as_float(series)
    if dtype == "int64":
        return _as_int(series)
    if dtype == "bool":
        return _as_bool(series)
    return _as_str(series)


def _check_required(raw: pd.DataFrame, required: Sequence[str], non_null: Sequence[str]) -> None:
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"archive is missing required column(s): {missing}")
    for col in non_null:
        nulls = raw[col].isna()
        if nulls.any():
            first = int(nulls.to_numpy().argmax())
            raise ValueError(
                f"cannot build observations: {int(nulls.sum())} row(s) with null {col!r} "
                f"(first at row {first}: {raw.iloc[first].to_dict()})"
            )


def observation_frame_from_raw(raw: pd.DataFrame, kind: ObservationKind) -> pd.DataFrame:
    """Convert a raw archive frame to the Observation frame for *kind*.

    Returns the schema's columns in schema order (no `source_id`/`kind`; the
    reader's `_finalize` adds those). *raw* may be empty.
    """
    is_vp = kind is ObservationKind.VEHICLE_POSITION
    schema: TableSchema = OBSERVATION_VP_SCHEMA if is_vp else OBSERVATION_TU_SCHEMA
    if len(raw):
        _check_required(
            raw,
            _VP_REQUIRED if is_vp else _TU_REQUIRED,
            _VP_NON_NULL if is_vp else _TU_NON_NULL,
        )
    renames = {} if is_vp else _TU_RENAMES
    columns = {
        col.name: _convert(_source_column(raw, renames.get(col.name, col.name)), col.dtype)
        for col in schema.columns
    }
    return pd.DataFrame(columns, index=raw.index)
