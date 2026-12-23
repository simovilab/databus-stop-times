"""Like-for-like MAE and coverage: predictors compared on the same prediction moments."""

from __future__ import annotations

from stoptimes.core.domain.models import ValidationResult
from stoptimes.val.scoring.cases import assign_cases
from stoptimes.val.scoring.metrics import compute_metrics

_ACTUAL = 10_000.0


def _row(
    pid: str, error: float, made_at: float, stop: str = "s1", trip: str = "t1"
) -> ValidationResult:
    return ValidationResult(
        trip_key=trip,
        predictor_id=pid,
        stop_id=stop,
        stop_sequence=1,
        error_s=error,
        horizon_s=_ACTUAL - made_at,
        predicted_arrival_epoch=_ACTUAL + error,
        actual_arrival_epoch=_ACTUAL,
        made_at_epoch=made_at,
    )


def _by_id(results: list[ValidationResult]) -> dict:
    return {m.predictor_id: m for m in compute_metrics(results).per_predictor}


def test_ticks_are_paired_although_made_at_differs() -> None:
    rows = [
        _row("gtfsrt", 10, 970), _row("schedule", 20, 1000), _row("model", 30, 1003),
        _row("gtfsrt", 10, 1001), _row("schedule", 20, 1015), _row("model", 30, 1018),
    ]
    assert assign_cases(rows) == [0, 0, 0, 1, 1, 1]
    for m in _by_id(rows).values():
        assert (m.common_count, m.coverage) == (2, 1.0)
        assert m.common_mae == m.mae


def test_predictor_that_skips_hard_cases_is_compared_on_the_shared_ones() -> None:
    rows = [
        _row("schedule", 10, 1000), _row("model", 8, 1003),
        _row("schedule", 274, 1015),  # the model skipped this hard case
        _row("schedule", 10, 1030), _row("model", 12, 1033),
    ]
    m = _by_id(rows)
    assert m["schedule"].mae == 98.0 and m["schedule"].count == 3
    assert m["schedule"].common_mae == 10.0 and m["model"].common_mae == 10.0
    assert m["schedule"].common_count == m["model"].common_count == 2
    assert m["schedule"].coverage == 1.0 and m["model"].coverage == 2 / 3


def test_predictors_missing_in_some_ticks_do_not_shift_pairing() -> None:
    rows = [
        _row("gtfsrt", 1, 990), _row("schedule", 2, 1000), _row("model", 3, 1003),
        _row("model", 3, 1018),  # tick 2: only the model
        _row("schedule", 2, 1030),  # tick 3: only the schedule
        _row("gtfsrt", 1, 1020), _row("model", 3, 1048),  # tick 4
        _row("gtfsrt", 1, 1040), _row("schedule", 2, 1060), _row("model", 3, 1063),
    ]
    assert assign_cases(rows) == [0, 0, 0, 1, 2, 3, 3, 4, 4, 4]


def test_known_limit_two_partial_ticks_in_emission_order_read_as_one() -> None:
    rows = [_row("a", 1, 1000), _row("b", 1, 1000), _row("a", 1, 1015), _row("b", 1, 1030)]
    assert assign_cases(rows) == [0, 0, 1, 1]  # the last two were different ticks


def test_emission_order_survives_a_predictor_absent_from_the_first_tick() -> None:
    first = [_row("a", 1, 1000), _row("b", 1, 1000), _row("a", 1, 1015), _row("b", 1, 1015)]
    late = [
        _row("b", 1, 1000, stop="s2"),  # "a" skipped the first tick of this stop
        _row("a", 1, 1015, stop="s2"), _row("b", 1, 1015, stop="s2"),
    ]
    other = [_row("a", 1, 1000, stop="s3"), _row("b", 1, 1000, stop="s3")]
    assert assign_cases(first + late + other) == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_stops_and_trips_are_separate_cases_even_when_rows_interleave() -> None:
    rows = [
        _row("a", 1, 1000, stop="s1"), _row("a", 1, 1000, stop="s2"),
        _row("b", 1, 1000, stop="s1"), _row("b", 1, 1000, stop="s2"),
        _row("a", 1, 1000, trip="t2"),
    ]
    assert assign_cases(rows) == [0, 1, 0, 1, 2]


def test_no_shared_case_gives_no_like_for_like_mae() -> None:
    rows = [_row("a", 5, 1000, stop="s1"), _row("b", 7, 1000, stop="s2")]
    m = _by_id(rows)
    assert m["a"].common_mae is None and m["a"].common_count == 0
    assert m["a"].coverage == 0.5
    assert compute_metrics(rows).to_records()[0]["common_mae"] is None


def test_single_predictor_and_empty_input() -> None:
    m = _by_id([_row("a", 5, 1000), _row("a", -7, 1015)])["a"]
    assert (m.common_mae, m.common_count, m.coverage) == (6.0, 2, 1.0)
    assert assign_cases([]) == []
    assert compute_metrics([]).per_predictor == []


def test_stored_results_keep_insertion_order() -> None:
    from stoptimes.val.storage.sqlite import SqliteStorage

    rows = [_row("b", 1, 1000), _row("a", 2, 990), _row("b", 3, 1015)]
    with SqliteStorage(":memory:") as store:
        store.save_results(rows)
        assert store.load_results() == rows


def test_cli_report_shows_like_for_like_and_coverage(tmp_path) -> None:
    from stoptimes.val.cli.main import app
    from stoptimes.val.storage.parquet_export import export_results
    from typer.testing import CliRunner

    path = tmp_path / "r.parquet"
    export_results([_row("a", 8, 1000), _row("b", 10, 1000), _row("b", 274, 1015)], path)
    result = CliRunner().invoke(app, ["report", str(path)], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "Like-for-like" in result.output and "Coverage" in result.output
    assert "only the 1 prediction" in result.output and "50%" in result.output
