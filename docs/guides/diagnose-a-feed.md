# Check a feed

`stoptimes diagnose` tells you whether a feed is good enough to model, before you spend
time on training.

```bash
stoptimes diagnose \
  --static ./gtfs.zip \
  --vehicle-positions ./archive --vehicle-positions-format archive_parquet \
  --source demo
```

It looks for unmatched trips, missing shape distances, gaps in positions, stale records and
mismatches between schedule and feed. It prints a verdict and a table of findings, each
with what it blocks and what to do.

| Verdict or severity | Meaning |
|---|---|
| `blocker` | Something cannot work until you fix this, for example no vehicle positions. |
| `degraded` | You can model, but you lose accuracy or coverage. |
| `info` | Worth knowing, including checks the data could not support. |

The exit code is 0 even when the feed has problems. Non-zero means a location could not be
read.

## Options

- `--trip-updates` adds the agency's predictions. Without them there is nothing to compare
  your model with.
- `--from` and `--to` limit how much of a large archive is read. Without them every
  matching file is loaded into memory.
- `--majority-threshold` (default 0.5): a mismatch affecting at least this share of rows
  is a `blocker` instead of `degraded`.
- `--json` prints the report for a script.

All flags: [CLI reference](../reference/cli.md#stoptimes-diagnose).
