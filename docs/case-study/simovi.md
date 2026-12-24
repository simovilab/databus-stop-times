# Case study: SIMOVI

SIMOVI, the first user of StopTimes, runs two very different agencies with the same code;
only the agency files differ.

| | MBTA | bUCR |
|---|---|---|
| Kind | Large public agency (Boston) | SIMOVI's small university bus |
| Agency file | `examples/agencies/mbta.yaml` | `examples/agencies/bucr.yaml` |
| Feed | Standard GTFS-Realtime with trip IDs | Raw positions without trip IDs; databus publishes the feed |
| Poll interval | 15 s | 5 s |
| Arrival radius / shape threshold | 40 m / 30 m | 30 m / 25 m |
| Time zone, holidays | `America/New_York`, `US_MA` | `America/Costa_Rica`, `CR` |
| Pinned model | none: best score wins | a pinned model and a fallback |

The bUCR feed URLs in the example point at a local development server.

The pin exists because choosing by score alone was not yet trusted for bUCR's production
traffic. See [selection](../concepts/models.md#scope-and-selection).

## What is still agency-specific

The goal is that nothing in `packages/` is tied to an agency. One part still is: bUCR's raw
positions have no trip IDs, so code in `stoptimes/train/sources/` cleans the trace, cuts
each vehicle's day into legs and matches every leg to a scheduled trip
([write-up](../research/SESSION_2026-11-09_BUCR_INFERRED_TRIPS.md)). Do not expect it to
work for another feed without trip IDs.

## databus

databus, SIMOVI's backend, has its own prediction path and builds its own feed. The chosen
direction is a separate prediction service that hands predictions to that feed builder.
This work is paused. See [databus integration](../DATABUS_INTEGRATION.md).
