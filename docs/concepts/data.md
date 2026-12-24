# From feed to frame

StopTimes turns a realtime feed into three tables: observations, arrivals and the frame.

| Table | One row is | Made by |
|---|---|---|
| Observations | One vehicle position, or one stop prediction from a TripUpdate | `record start`, `data add` |
| Arrivals | One real arrival of a bus at a stop | `data arrivals` |
| Frame | One vehicle position and one upcoming stop | `data frame` |

## Observations

The `kind` column says which it is: `vehicle_position` or `trip_update`. GTFS-Realtime
protobuf, GTFS-Realtime JSON, recorded parquet archives and AVL CSV files (with a column
mapping) all become the same table, so later steps do not care where the data came from.

All times are UTC with nanosecond resolution. `ts` is the record's own time and
`ingested_at` is when StopTimes read it. The gap between them shows how stale a feed is.

The recorder partitions vehicle positions by `year/month/day/route_id` and trip updates by
`year/month/day`.

## Arrivals

An arrival is the ground truth: models learn from it and validation scores against it. A
published TripUpdate is only a prediction, so it is never used as truth.

`data arrivals` matches each position to the trip's shape and stops. Three settings in the
agency file decide when a bus has arrived: `arrival_radius_m`, `dwell_s` and
`shape_threshold_m`. Each arrival records its `method` (`reported`, `map_matched` or
`interpolated`) and, when derived, a `confidence`.

Arrivals are keyed by **stop sequence**, not stop ID, because a loop route visits the same
stop twice in one trip.

## The frame

For each position, the frame has one row for each stop still ahead (up to
`--max-stops-ahead`), with features such as distance to the stop, stops ahead and hour, and
the target: the real arrival, or the delay against the schedule.

Rows with no matching arrival are dropped; `--keep-unlabeled` keeps them. A *live* frame
(`--live`) holds richer features; see [Live features](../guides/live-features.md).

Training does not need GTFS-Realtime. An experiment can point at any prepared table with
the right columns. A GTFS schedule is needed to derive arrivals, to build schedule features
and baselines, and to publish TripUpdates.

Full column lists: [data contract](../CONTRACTS.md#2-data-canonical-data-tables).
