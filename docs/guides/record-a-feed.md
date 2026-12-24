# Record a feed

Keep a live GTFS-Realtime feed for weeks, so you have data to train and validate on.

## 1. Write an agency file

Every command that reads your feed uses this one file.

```yaml
# agencies/myagency.yaml
name: myagency
gtfs_static_url: https://example.invalid/gtfs.zip
vehicle_positions_url: https://example.invalid/VehiclePositions.pb
trip_updates_url: https://example.invalid/TripUpdates.pb
poll_interval_s: 15
timezone: UTC
arrival_radius_m: 40.0
dwell_s: 0.0
shape_threshold_m: 30.0
```

If a feed needs a key, use `auth_env`: it maps a header name to the name of an environment
variable. Never write the key in the file. All fields:
[source contract](../CONTRACTS.md#1-source-feed-and-agency-descriptions).

## 2. Check, then record

```bash
# poll and parse, write nothing
stoptimes record start --source myagency --sources-dir ./agencies --duration 1 --dry-run

# record until you stop it (Ctrl-C or SIGTERM)
stoptimes record start --source myagency --sources-dir ./agencies \
  --spool-dir ./spool --status-dir ./status
```

For weeks of recording, run it under systemd or another supervisor. Useful flags:
`--duration` (seconds), `--feeds vp,tu`, and `--out` (a local path or `s3://bucket/prefix`).

## 3. See how much you have

```bash
stoptimes record status --source myagency --sources-dir ./agencies \
  --spool-dir ./spool --status-dir ./status --json
```

It reports rows, time range and size of the spool, and the last poll.

## Compaction

`stoptimes record compact` moves spooled data into daily archive files. It is not yet
general: its options (`--alias`, `--bucket`, `--endpoint`, `--feed mbta_vp|bucr_navsat`)
fit SIMOVI's storage only. Try it with `--dry-run` first.

Next: [check the feed](diagnose-a-feed.md) before you train on it.
